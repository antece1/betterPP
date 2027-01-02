# SPDX-License-Identifier: AGPL-3.0-only
# 移植自 MaaPetit（https://github.com/architect9331/MaaPetit，原作者 architect9331 及贡献者，AGPL-3.0-only）的测试，改动见 tests/petit/conftest.py。
"""Fake msvcrt.locking shared by the file lock tests."""

import os


class FakeMsvcrt:
    """Record lock calls with the file position and size they saw.

    A held lock makes LK_LOCK give up with OSError, like Windows after its retries.
    """

    LK_UNLCK, LK_LOCK, LK_NBLCK, LK_RLCK, LK_NBRLCK = range(5)

    def __init__(self, *, held=False):
        self.held = held
        self.calls = []

    def locking(self, fd, mode, nbytes):
        self.calls.append((mode, nbytes, os.lseek(fd, 0, os.SEEK_CUR), os.fstat(fd).st_size))
        if mode == self.LK_LOCK and self.held:
            raise OSError(36, "Resource deadlock avoided")
