# Durable execution reservation binding

BKJ1 type 10 associates one exact reservation ticket with
an existing request, session, model digest and partition.

Existing record types 1-9 retain their encoding.
Record size remains 648 bytes; storage frames remain 680.

The reservation ticket occupies bytes 88-143.
The partition occupies bytes 144-147.
Other payload bytes remain canonical zero padding.

The association is committed through the existing
exclusive Store before it is exposed to its owner.

A reservation can belong to one execution identity.
Current nonfenced ownership permits one active reservation
per stage and one optional standby per execution.
Multiple executions sharing one reservation require
future independently bounded session resource accounting.

Persistent binding validation is not live authorization.
The live layer must separately verify consent, resource
limits, heartbeat freshness, authenticated peer identity,
incarnation, epoch, command sequence and token position.

A restart preserves unresolved resource ownership and its
historical association but makes old bindings noncurrent.
Recovered reservations cannot be silently reassigned.

Bound standby promotion transfers the association to the
replacement serial and fences the superseded primary.
The original primary's resources remain reserved until
exact trusted cleanup. Fencing is not cleanup evidence.

An active route change invalidates execution readiness.
All three current active stages and the existing replay
boundary must validate before further commitments.

The requirement for durable bindings is sticky.
Cleanup cannot restore an execution to legacy mode.

Terminal executions cannot use bindings for new inference.
Exact supervisor-authorized resource cleanup remains
possible. Authenticated unload and close handling require
the subsequent transport integration.

This step tests the real durable Store and Registry,
including SIGKILL and kernel-limited partial writes.

The commitment fixtures test persistent metadata only.
No durable resident model commands are enabled, and actual
distributed model replay after controller death remains
a separate acceptance milestone.

No physical or production deployment is implied.
