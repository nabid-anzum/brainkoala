# Consumer hardware first

BrainKoala is designed to utilize devices that
contributors already own.

No specialized AI accelerator purchase is required.

The primary target is ordinary consumer hardware:

- CPU-only laptops and desktops.
- Integrated-graphics computers.
- Apple Silicon and Intel computers.
- Windows and Linux computers.
- Android phones and tablets.
- iPhones and iPads.

Participation is voluntary and subject to device
capabilities, operating-system restrictions and
contributor-authorized resource limits.

The portable CPU implementation is the baseline.
Optimized CPU instructions and compatible existing
integrated GPUs should be used where validated.

CUDA, ROCm, Vulkan, Metal, Accelerate and related
technologies are optional acceleration paths.
They are not mandatory hardware requirements.

Users must not be required to purchase a dedicated
GPU to contribute resources or access AI chat.

The application should detect device capabilities
automatically and select a compatible backend.

The scheduler must assign workloads based on
measured device performance, available memory,
connectivity, reliability and supported operations.

Weaker devices may execute smaller compatible
partitions or other useful workloads where doing
so improves overall network efficiency.

Idle memory or advertised resources do not by
themselves establish a useful contribution.

Mobile execution must respect foreground and
background restrictions, battery level, thermal
conditions, memory pressure and network consent.

No always-on mobile execution guarantee is made.

The first physical deployment uses the project
owner's existing three Apple M1 MacBooks and VPS.
No new accelerator purchase is planned.

Users can access the future web chat interface
without installing a worker or possessing powerful
local hardware, subject to credit and capacity rules.

Mobile worker support, optimized accelerator
backends and graphical applications are future
implementation and validation targets.
