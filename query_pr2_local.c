/* Query only. Never claim or export a queue. Compile against the pinned UAPI. */
#include <fcntl.h>
#include <mflashkv/local_uapi.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/ioctl.h>
#include <unistd.h>

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    struct mflashkv_local_claim query = {0};
    query.target.index = atoi(argv[1]);
    query.target.qid = atoi(argv[2]);
    int fd = open("/dev/mflashkv_target", O_RDWR | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) {
        perror("open /dev/mflashkv_target");
        return 1;
    }
    if (ioctl(fd, MFLASHKV_LOCAL_QUERY, &query)) {
        perror("MFLASHKV_LOCAL_QUERY");
        close(fd);
        return 1;
    }
    if (close(fd)) return 1;
    const struct mflashkv_endpoint *e = &query.target.endpoint;
    if (e->abi != MFLASHKV_ABI || e->buffer_kind != MFLASHKV_BUFFER_HBM ||
        e->nsid != 1 || e->qid != query.target.qid || e->buffer_slots != e->depth ||
        query.target.index != (unsigned)atoi(argv[1]) || e->qid != (unsigned)atoi(argv[2])) {
        fprintf(stderr, "Expected an ABI 6 Exclusive HBM endpoint on namespace 1\n");
        return 1;
    }
    printf("%u %llu %u ", e->depth, (unsigned long long)e->ns_blocks, e->lba_bytes);
    for (int i = 0; i < 16; ++i) printf("%02x", query.ipc.gpu_uuid[i]);
    puts("");
    return 0;
}
