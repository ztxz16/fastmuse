#pragma once
#include <cerrno>
#include <cstring>
#include <stdexcept>
#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <strings.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace fastmuse::http::net {
#ifdef _WIN32
using Socket = SOCKET;
constexpr Socket invalid = INVALID_SOCKET;
constexpr int sendFlags = 0, addressOption = SO_EXCLUSIVEADDRUSE;
struct Runtime {
    Runtime() {
        WSADATA data{};
        if (WSAStartup(MAKEWORD(2, 2), &data))
            throw std::runtime_error("Cannot initialize Winsock");
    }
    ~Runtime() { WSACleanup(); }
};
inline void close(Socket fd) { closesocket(fd); }
inline Socket nonblocking(Socket fd) {
    u_long mode = 1;
    if (fd != invalid && ioctlsocket(fd, FIONBIO, &mode)) {
        close(fd);
        return invalid;
    }
    return fd;
}
inline Socket listener() {
    return nonblocking(WSASocketW(AF_INET, SOCK_STREAM, IPPROTO_TCP, nullptr, 0, WSA_FLAG_NO_HANDLE_INHERIT));
}
inline Socket accept(Socket fd) { return nonblocking(::accept(fd, nullptr, nullptr)); }
inline int poll(pollfd *fds, size_t n, int timeout) { return WSAPoll(fds, static_cast<ULONG>(n), timeout); }
inline bool retry() {
    int e = WSAGetLastError();
    return e == WSAEWOULDBLOCK || e == WSAEINTR;
}
inline bool equal(const char *a, const char *b, size_t n) { return _strnicmp(a, b, n) == 0; }
#else
using Socket = int;
constexpr Socket invalid = -1;
constexpr int sendFlags = MSG_NOSIGNAL, addressOption = SO_REUSEADDR;
struct Runtime {};
inline void close(Socket fd) { ::close(fd); }
inline Socket listener() { return socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0); }
inline Socket accept(Socket fd) { return accept4(fd, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC); }
inline int poll(pollfd *fds, size_t n, int timeout) { return ::poll(fds, n, timeout); }
inline bool retry() { return errno == EAGAIN || errno == EINTR; }
inline bool equal(const char *a, const char *b, size_t n) { return strncasecmp(a, b, n) == 0; }
#endif
inline void enable(Socket fd, int level, int name) {
    int one = 1;
    setsockopt(fd, level, name, reinterpret_cast<const char *>(&one), sizeof(one));
}
} // namespace fastmuse::http::net
