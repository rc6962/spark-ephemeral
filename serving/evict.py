"""Reclaim Linux page cache on DGX Spark unified memory via posix_fadvise(DONTNEED)."""
import os
import sys


def evict_paths(roots):
    """Advise the kernel to drop page cache for all regular files under roots."""
    for root in roots:
        if not os.path.exists(root):
            continue
        if os.path.isfile(root):
            _evict_file(root)
            continue
        for dp, _, fns in os.walk(root):
            for fn in fns:
                _evict_file(os.path.join(dp, fn))


def _evict_file(path):
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            size = os.fstat(fd).st_size
            if size > 0:
                os.posix_fadvise(fd, 0, size, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


if __name__ == "__main__":
    targets = sys.argv[1:] or ["/workspace/models"]
    evict_paths(targets)
