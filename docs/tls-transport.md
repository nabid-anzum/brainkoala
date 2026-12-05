# Authenticated TLS transport

The optional transport library is an initial Linux
backend using externally built OpenSSL 3.5.10.

TLS is disabled by default. The existing inference
and protocol libraries remain independently buildable.

## Build

Supply a separately verified OpenSSL installation:

    cmake -S . -B build \
      -DBRAINKOALA_ENABLE_TLS=ON \
      -DOPENSSL_ROOT_DIR=/path/to/openssl \
      -DOPENSSL_USE_STATIC_LIBS=TRUE \
      -DBRAINKOALA_OPENSSL_PROGRAM=/path/to/openssl/bin/openssl

When testing is enabled, the OpenSSL command-line
program is used to generate temporary test credentials.

The source release, signing fingerprints, checksum
and license are recorded in third_party/openssl.

## Ownership and authentication

TlsContext holds the role, explicit trust anchors,
local certificate and private key.

Socket owns an already-connected TCP descriptor.
TlsChannel adopts it and enforces nonblocking mode.

The initial backend requires the owning executable
to ignore SIGPIPE before any channels are created
and preserve that signal policy. The library itself
does not modify process signal handlers.

Both peers require certificate verification, TLS 1.3
and an explicitly expected certificate DNS identity.

Wildcard and common-name fallback are disabled.
DNS certificate names are authorization identifiers;
the transport does not perform DNS resolution.

Early data and session tickets are disabled.
An application channel is unavailable until identity
validation has succeeded.

## Resource bounds

Every operation accepts a steady-clock deadline and
optional cancellation token. The maximum initial
deadline horizon is 120 seconds.

Socket waits use polling intervals of at most 25 ms.
Cancellation is cooperative and is not a hard
real-time scheduling guarantee.

The transport has a fixed 16 KiB plaintext input
buffer. Writes are split into at most 16 KiB chunks.

Frames are parsed through the accepted incremental
protocol decoder and its shared MemoryBudget.

A failed operation permanently closes the channel.
No application frame is returned until complete
validation succeeds.

Partial writes may have reached the peer before
failure. Higher-level sequencing and transactional
request recovery are still required.

One serialized owner operates each channel.
Concurrent access to one channel is unsupported.

shutdown() performs a deadline-bounded TLS
close_notify exchange. close() immediately disposes
of the connection without a graceful TLS shutdown.

## Limitations

This library does not implement a public listener,
connection manager, worker registry, signed model
assignment, replay protection or distributed commit.

Trust-anchor and certificate files are local trusted
configuration. Interactive encrypted-key loading,
production key storage, revocation and renewal are
not yet implemented.

TLS library allocations, certificate parsing,
socket buffers and thread stacks are not included
in the existing tensor/frame payload budget.

The initial certificate-list limit is 64 KiB.
Process-wide connection quotas and admission control
remain future controller responsibilities.

Initial TCP tests use ephemeral loopback ports in
an isolated network namespace. Test keys reside
only in disposable temporary storage.

Linux TLS support is optional. macOS and Windows
transport implementations and enabled CI builds
remain pending.
