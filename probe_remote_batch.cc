// Standalone hardware validation; link against the pinned MFlashKV CUDA library.
#include "common.hpp"

#include <algorithm>
#include <array>
#include <numeric>
#include <random>
#include <vector>

using namespace mflashkv;
namespace io = mflashkv::cuda;
using example::check;

constexpr uint32_t capacity = 513;
constexpr size_t bytes = size_t(capacity) * kBlockBytes;
constexpr std::array<uint32_t, 10> counts{0, 1, 254, 255, 256, 257, 510, 511, 513, 1};

struct Workspace {
    IoRequest items[capacity];
    IoStatus results[capacity];
    uint32_t count;
    IoBatch batch;
};

int main(int argc, char** argv) {
    if (argc != 8 || (std::strcmp(argv[1], "read") && std::strcmp(argv[1], "write"))) {
        std::fprintf(stderr, "Usage: probe_remote_batch read|write DIR GPU HCA GID FIRST_BLOCK CONFIRM\n");
        return 2;
    }
    const bool write = std::strcmp(argv[1], "write") == 0;
    io::IoContext* context = nullptr;
    io::IoLink link;
    io::IoBuffer buffer;
    Workspace* device = nullptr;
    uint8_t* pages = nullptr;
    cudaStream_t stream = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    int rc = 0;
    try {
        const std::string dir = argv[2];
        const auto first = example::Session::number<uint64_t>(argv[6]);
        const auto confirmation = std::to_string(first) + ":" + std::to_string(capacity);
        if (write && confirmation != argv[7])
            throw std::runtime_error("Confirm exact disposable FIRST:COUNT range");

        io::LinkOptions remote;
        std::ifstream target(dir + "/target.bin", std::ios::binary);
        if (!target.read(reinterpret_cast<char*>(&remote.endpoint), sizeof(remote.endpoint)) ||
            target.peek() != EOF || remote.endpoint.depth != 256)
            throw std::runtime_error("Expected a fresh depth-256 endpoint");
        remote.first_block = first;
        remote.block_count = capacity;
        io::ContextOptions options;
        options.gpu = example::Session::number<int>(argv[3]);
        options.hca = argv[4];
        options.gid_index = example::Session::number<int>(argv[5]);
        check(io::create_context(options, &context), "create_context");
        mflashkv_endpoint peer{};
        check(io::prepare_link(context, remote, &link, &peer), "prepare_link");
        example::save(dir + "/peer.bin", &peer, sizeof(peer));
        std::fprintf(stderr, "Connect the new peer on target, then press Enter.\n");
        if (std::getchar() == EOF) throw std::runtime_error("Missing connection acknowledgement");
        check(io::activate_link(&link), "activate_link");

        check(cudaMalloc(&pages, bytes));
        check(io::register_buffer(context, pages, bytes, &buffer), "register_buffer");
        check(cudaMalloc(&device, sizeof(Workspace)));
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        Workspace host{};
        host.batch = {link.device, {device->items, &device->count, capacity}, device->results};
        check(cudaMemcpyAsync(&device->batch, &host.batch, sizeof(host.batch), cudaMemcpyHostToDevice, stream));

        std::vector<uint8_t> expected(bytes), actual(bytes);
        // Deterministic independent bytes for each physical block, independent of request order.
        std::mt19937 rng(0x4d464b56);
        for (auto& value : expected) value = static_cast<uint8_t>(rng());
        std::array<uint32_t, capacity> order{};
        std::iota(order.begin(), order.end(), 0);
        auto enqueue = [&] {
            const auto result = io::submit_batches(&device->batch, 1, stream,
                                                   write ? Operation::Write : Operation::Read);
            return result ? result : io::finish_batches(&device->batch, 1, stream);
        };
        check(cudaStreamSynchronize(stream));
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        const int capture_rc = enqueue();
        const auto end_capture = cudaStreamEndCapture(stream, &graph);
        check(capture_rc, "capture submit/finish");
        check(end_capture);
        check(cudaGraphInstantiate(&exec, graph, 0));

        uint64_t submitted = 0;
        for (bool replay : {false, true}) {
            for (auto count : counts) {
                std::shuffle(order.begin(), order.end(), rng);
                for (uint32_t i = 0; i < capacity; ++i) {
                    const auto slot = order[i];
                    host.items[i] = {slot, pages + size_t(slot) * kBlockBytes, buffer.view.lkey};
                }
                host.count = count;
                check(cudaMemcpyAsync(device->items, host.items, sizeof(host.items), cudaMemcpyHostToDevice, stream));
                check(cudaMemcpyAsync(&device->count, &host.count, sizeof(host.count), cudaMemcpyHostToDevice, stream));
                if (write)
                    check(cudaMemcpyAsync(pages, expected.data(), bytes, cudaMemcpyHostToDevice, stream));
                else
                    check(cudaMemsetAsync(pages, 0xa5, bytes, stream));
                if (replay)
                    check(cudaGraphLaunch(exec, stream));
                else
                    check(enqueue(), "eager submit/finish");
                check(cudaMemcpyAsync(host.results, device->results, sizeof(host.results), cudaMemcpyDeviceToHost, stream));
                if (!write)
                    check(cudaMemcpyAsync(actual.data(), pages, bytes, cudaMemcpyDeviceToHost, stream));
                io::DeviceLink snapshot{};
                check(cudaMemcpyAsync(&snapshot, link.device, sizeof(snapshot), cudaMemcpyDeviceToHost, stream));
                check(cudaStreamSynchronize(stream));
                submitted += count;
                if (snapshot.state.fault || snapshot.statistics.nvme_submitted != submitted)
                    throw std::runtime_error("Link fault or unexpected number of SSD submissions");
                for (uint32_t i = 0; i < count; ++i) {
                    if (host.results[i].code != IoCode::Success) {
                        std::fprintf(stderr, "request=%u code=%u sct=%u sc=%u\n", i,
                                     unsigned(host.results[i].code), host.results[i].nvme_sct, host.results[i].nvme_sc);
                        throw std::runtime_error("I/O failed");
                    }
                }
                if (!write) {
                    for (uint32_t i = 0; i < capacity; ++i) {
                        const auto offset = size_t(order[i]) * kBlockBytes;
                        const auto start = actual.begin() + offset;
                        const auto end = start + kBlockBytes;
                        const bool correct = i < count ? std::equal(start, end, expected.begin() + offset)
                                                       : std::all_of(start, end, [](uint8_t x) { return x == 0xa5; });
                        if (!correct) throw std::runtime_error("Payload or untouched page mismatch");
                    }
                }
                std::printf("PASS %s %s count=%u submitted=%llu\n", argv[1], replay ? "graph" : "eager", count,
                            static_cast<unsigned long long>(submitted));
                std::fflush(stdout);
            }
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        rc = 1;
    }
    // Retire all graph references before closing the context and freeing registrations.
    if (stream && cudaStreamSynchronize(stream) != cudaSuccess) rc = 1;
    if (exec && cudaGraphExecDestroy(exec) != cudaSuccess) return 1;
    if (graph && cudaGraphDestroy(graph) != cudaSuccess) return 1;
    if (context && io::close_context(&context)) return 1;
    if (stream && cudaStreamDestroy(stream) != cudaSuccess) rc = 1;
    if (device && cudaFree(device) != cudaSuccess) rc = 1;
    if (pages && cudaFree(pages) != cudaSuccess) rc = 1;
    if (!rc) std::printf("PASS %s all 20 batch cases\n", argv[1]);
    return rc;
}
