/* newlib 最小系统调用：stdout/stderr 重定向到 USART2，不使用堆。 */
#include <errno.h>
#include <sys/stat.h>

#include "board.h"

int _write(int fd, const char *buf, int len) {
  (void)fd;
  uart_write(buf, len);
  return len;
}

void *_sbrk(int incr) {
  (void)incr;
  errno = ENOMEM;
  return (void *)-1;
}

int _close(int fd) { (void)fd; return -1; }
int _fstat(int fd, struct stat *st) { (void)fd; st->st_mode = S_IFCHR; return 0; }
int _isatty(int fd) { (void)fd; return 1; }
int _lseek(int fd, int ptr, int dir) { (void)fd; (void)ptr; (void)dir; return 0; }
int _read(int fd, char *ptr, int len) { (void)fd; (void)ptr; (void)len; return 0; }
