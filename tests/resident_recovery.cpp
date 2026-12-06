#include "brainkoala/distributed/resident_replay.hpp"
#include "brainkoala/distributed/resident_generation.hpp"
#include "brainkoala/core/tokenizer.hpp"
#include <openssl/evp.h>

#include "../src/distributed/fleet_control_runtime.hpp"
#include "../src/distributed/link_probe_runtime.hpp"
#include "brainkoala/distributed/calibration_wire.hpp"

#include <cstdlib>
#include "../src/distributed/private_supervisor.hpp"

#include "brainkoala/distributed/resident_wire.hpp"

#include <thread>
#include <bit>

namespace fr=brainkoala::distributed::fleet_runtime;
namespace fl=brainkoala::distributed::fleet;
namespace rw=brainkoala::distributed::resident_wire;
namespace rt=brainkoala::distributed::runtime;
namespace ps=brainkoala::distributed::private_supervisor;
namespace tr=brainkoala::transport;
namespace bp=brainkoala::protocol;
namespace bc=brainkoala::core;
namespace fs=std::filesystem;

using namespace std::chrono_literals;

constexpr std::uint64_t mib=1024ULL*1024ULL;

constexpr std::array<std::uint64_t,3> weights{
    254850048,141603840,254852352
};

constexpr std::array<fl::Resources,3> needs{{
    {320*mib,1},{192*mib,1},{320*mib,1}
}};

struct Config final {
    std::string worker;
    fs::path fixture;
    fs::path roster;
    std::string model;
    fs::path output;
};

bp::Identifier id(unsigned value) {
    bp::Identifier result{};
    result[0]=static_cast<std::byte>(value);
    return result;
}

void wait_child(ps::Child& child,int expected) {

    const auto deadline=tr::Clock::now()+5s;

    while (
        child.running() &&
        tr::Clock::now()<deadline
    ) {

        child.poll();

        if (child.running()) {
            std::this_thread::sleep_for(20ms);
        }
    }

    fr::check(
        !child.running() && child.code()==expected,
        "Unexpected resident worker exit"
    );
}

void policy(
    const Config& cfg,
    std::size_t i,
    bool enabled,
    std::uint64_t memory
) {

    const auto path=cfg.fixture/
        ("policy-"+std::to_string(i));

    const auto temporary=path.string()+".new";

    {
        std::ofstream out(temporary);

        out
            << enabled << ' '
            << memory/mib
            << " 1 128 "
            << cfg.model << '\n';

        out.close();

        fr::check(
            bool(out),"Resident policy write failed"
        );
    }

    fs::rename(temporary,path);
}

struct Session final {
    bp::Identifier request{};
    bp::Identifier session{};
    std::array<std::uint64_t,3> serial{};
};

struct Remote final {

    std::unique_ptr<ps::Child> child;
    std::unique_ptr<fr::Peer> peer;
    std::uint64_t sequence=0;
    std::uint64_t used=0;

    rw::Command command(
        rw::Kind kind,
        const bp::ModelDigest& pin
    ) {

        rw::Command result{};

        result.kind=kind;
        result.device=peer->connection().device;
        result.epoch=peer->connection().epoch;
        result.sequence=++sequence;
        result.model=pin;

        return result;
    }

    rw::Reply perform(
        const rw::Command& command
    ) {

        const auto reply=peer->resident_operation(
            [&](tr::TlsChannel& channel,tr::Deadline deadline) {

                channel.write_wire(
                    rw::encode(command),deadline
                );

                rw::Record response{};

                channel.read_wire_exact(
                    response,deadline
                );

                return rw::decode_reply(
                    response,command
                );
            }
        );

        used=reply.used;

        return reply;
    }
};

namespace replay=brainkoala::distributed::resident_replay;
namespace rg=brainkoala::distributed::resident_generation;

std::vector<std::uint32_t> read_chat_prompt(
    const bc::ByteLevelTokenizer& tokenizer,
    const fs::path& path
) {

    std::ifstream input(path,std::ios::binary);

    fr::check(bool(input),"Cannot open private chat prompt");

    const auto line=[&] {

        std::string result;

        for (;;) {

            const auto value=input.get();

            fr::check(
                value!=std::char_traits<char>::eof(),
                "Incomplete chat prompt"
            );

            if (value=='\n') return result;

            fr::check(
                value!=0 && result.size()<8192,
                "Invalid private chat prompt"
            );

            result.push_back(static_cast<char>(value));
        }
    };

    const auto system=line();
    const auto user=line();

    fr::check(
        !user.empty() &&
        input.peek()==std::char_traits<char>::eof(),
        "Invalid private chat input"
    );

    std::vector<bc::ChatMessage> messages;

    if (!system.empty()) {
        messages.push_back({"system",system});
    }

    messages.push_back({"user",user});

    return tokenizer.encode_chat(messages,127);
}

std::string response_hex(std::string_view value) {

    constexpr char digits[]="0123456789abcdef";

    std::string result;

    result.reserve(value.size()*2);

    for (unsigned char byte:value) {
        result.push_back(digits[byte>>4]);
        result.push_back(digits[byte&15]);
    }

    return result;
}


bp::Binding logical_binding(
    const Session& session,
    const bp::ModelDigest& pin
) {

    bp::Binding result{};

    result.request=session.request;
    result.session=session.session;
    result.model=pin;
    result.epoch=1;
    result.sequence=1;

    return result;
}

struct Live final {

    unsigned identity;

    Session session;

    std::array<replay::History,3> history;

    std::uint32_t committed=0;
    bool opened=false;

    Live(unsigned number,const bp::ModelDigest& pin)
        : identity(number),
          session{id(number),id(number+100),{}},
          history{
              replay::History(logical_binding(session,pin),0),
              replay::History(logical_binding(session,pin),1),
              replay::History(logical_binding(session,pin),2)
          } {}
};

bp::ModelDigest digest_payload(const bp::Frame& frame) {

    const auto payload=frame.wire().subspan(bp::header_bytes);

    bp::ModelDigest digest{};

    std::size_t count=0;

    fr::check(
        EVP_Q_digest(
            nullptr,"SHA256",nullptr,
            payload.data(),payload.size(),
            reinterpret_cast<unsigned char*>(digest.data()),
            &count
        )==1 &&
        count==digest.size(),
        "SHA-256 replay digest failed"
    );

    return digest;
}

struct Result final {
    bc::Tensor output;
    bp::ModelDigest digest;
};

int main(int argc,char** argv) {

    try {

        fr::check(argc==7,"Invalid recovery arguments");

        fr::check(
            std::endian::native==std::endian::little &&
            sizeof(float)==4,
            "Reference export requires little-endian FP32"
        );

        const Config cfg{
            argv[1],argv[2],argv[3],argv[4],argv[5]
        };

        const std::string requested=argv[6];

        const bool chat_mode=requested.starts_with("chat-");

        const bool sampled=
            requested=="chat-sampled" ||
            requested=="chat-sampled-after-2";

        const bool cancel_chat=
            requested=="chat-cancel-before-0";

        std::string scenario=requested;

        if (chat_mode) {

            if (
                requested=="chat-normal" ||
                requested=="chat-sampled"
            ) {
                scenario="normal";
            } else if (requested=="chat-after-1") {
                scenario="after-1";
            } else if (cancel_chat) {
                scenario="before-0";
            } else if (requested=="chat-sampled-after-2") {
                scenario="after-2";
            } else {
                throw std::invalid_argument(
                    "Unknown chat recovery scenario"
                );
            }
        }

        std::optional<bc::ByteLevelTokenizer> tokenizer;

        std::array<std::vector<std::uint32_t>,2> prompts;

        if (chat_mode) {

            tokenizer.emplace(
                "/assets/tokenizer.json",
                "/assets/tokenizer_config.json",
                49152
            );

            prompts[0]=read_chat_prompt(
                *tokenizer,"/inputs/case0.txt"
            );

            prompts[1]=read_chat_prompt(
                *tokenizer,"/inputs/case1.txt"
            );

            fr::check(
                prompts[0].size()==41 &&
                prompts[1].size()==27 &&
                tokenizer->eos_token_id()==2,
                "Unexpected reference chat input"
            );
        }

        const bool insufficient=scenario=="insufficient";

        const bool inflight=
            scenario=="before-0" ||
            scenario=="before-1" ||
            scenario=="before-2" ||
            scenario=="after-0" ||
            scenario=="after-1" ||
            scenario=="after-2";

        const bool fault=
            scenario=="replace-0" ||
            scenario=="replace-1" ||
            scenario=="replace-2" ||
            inflight;

        fr::check(
            scenario=="normal" || insufficient || fault,
            "Unknown recovery scenario"
        );

        const std::size_t spare_stage=
            fault
                ? static_cast<std::size_t>(scenario.back()-'0')
                : 1;

        const auto* placement_setting=
            std::getenv("BK_PRIVATE_PLACEMENT_TEST");

        const std::string placement_mode=
            placement_setting
                ? placement_setting
                : "none";

        fr::check(
            placement_mode=="none" ||
            placement_mode=="protected" ||
            placement_mode=="three" ||
            placement_mode=="alternative" ||
            placement_mode=="stale",
            "Invalid private placement scenario"
        );

        const bool measured_placement=
            placement_mode!="none";

        const std::size_t worker_count=
            placement_mode=="three" ? 3 : 4;

        fr::check(
            !measured_placement ||
            (
                !chat_mode &&
                (
                    scenario=="normal" ||
                    (
                        placement_mode=="protected" &&
                        scenario=="replace-1"
                    )
                )
            ),
            "Unsupported measured execution scenario"
        );

        const auto pin=rt::hex<32>(cfg.model);

        rt::signal_policy();

        fs::current_path(cfg.fixture);

        const auto roster=fr::load_roster(cfg.roster);

        fr::check(roster.size()==4,"Expected four enrolled workers");

        const std::array<fl::Resources,4> reservations_needed{{
            needs[0],needs[1],needs[2],needs[spare_stage]
        }};

        const std::array<fl::Allocation,4> roles{
            fl::Allocation::active,
            fl::Allocation::active,
            fl::Allocation::active,
            fl::Allocation::standby
        };

        std::vector<fl::Enrollment> enrolled;

        for (std::size_t i=0;i<4;++i) {

            const std::string expected_dns=
                "worker-00"+std::to_string(i+1)+
                ".test.brainkoala.invalid";

            fr::check(
                roster[i].dns==expected_dns &&
                roster[i].enrollment.domain==
                    roster[0].enrollment.domain &&
                roster[i].enrollment.domain_limit==
                    fl::Resources{1536*mib,4},
                "Unexpected recovery enrollment"
            );

            enrolled.push_back(roster[i].enrollment);

            policy(
                cfg,i,true,
                insufficient && i==3
                    ? 128*mib
                    : reservations_needed[i].memory_bytes
            );
        }

        fl::Registry registry(enrolled,fr::lease_seconds);

        const tr::TlsContext context(
            tr::Role::controller,
            {"ca.pem","controller.pem","controller.key"}
        );

        std::array<rt::Socket,4> listeners{
            rt::listen_private(),
            rt::listen_private(),
            rt::listen_private(),
            rt::listen_private()
        };

        std::array<Remote,4> remotes;

        const auto scan=[&]() -> std::optional<std::size_t> {

            std::optional<std::size_t> lost;

            for (std::size_t i=0;i<4;++i) {

                if (!remotes[i].peer) continue;

                if (
                    remotes[i].peer->pulse()!=
                    fr::PulseResult::renewed
                ) {

                    fr::check(
                        !lost.has_value(),
                        "Multiple worker failures"
                    );

                    lost=i;
                }
            }

            return lost;
        };

        const auto pulse_all=[&] {

            fr::check(
                !scan().has_value(),
                "Unexpected worker disconnect"
            );
        };

        std::array<fl::Connection,4> connections{};

        for (std::size_t i=0;i<worker_count;++i) {

            auto& remote=remotes[i];

            remote.child=std::make_unique<ps::Child>();

            remote.child->launch(
                {
                    cfg.worker,
                    std::to_string(i),
                    std::to_string(rt::port(listeners[i])),
                    ps::hex_id(roster[i].enrollment.device),
                    (
                        cfg.fixture/
                        ("policy-"+std::to_string(i))
                    ).string(),
                    cfg.model
                },
                cfg.fixture,
                "/dev/null",
                cfg.output/("worker-"+std::to_string(i)+".log")
            );

            remote.peer=fr::accept_peer(
                registry,roster[i],context,listeners[i]
            );

            fr::check(bool(remote.peer),"Worker enrollment failed");

            connections[i]=remote.peer->connection();

            pulse_all();
        }


        namespace lp=
            brainkoala::distributed::link_probe;

        namespace lpr=
            brainkoala::distributed::link_probe_runtime;

        namespace pl=
            brainkoala::distributed::placement;

        const auto* measurement_setting=
            std::getenv("BK_PRIVATE_LINK_TEST");

        const std::string measurement_mode=
            measurement_setting
                ? measurement_setting
                : "none";

        fr::check(
            measurement_mode=="none" ||
            measurement_mode=="measure" ||
            measurement_mode=="replay" ||
            measurement_mode=="withdraw",
            "Invalid private measurement scenario"
        );

        const bool measuring=
            measurement_mode!="none";

        std::array<pl::Profile,4> profiles{};

        constexpr auto control_bytes=
            static_cast<std::uint64_t>(
                rw::Record{}.size()
            );

        constexpr auto header_bytes=
            static_cast<std::uint64_t>(
                bp::header_bytes
            );

        constexpr auto token_bytes=
            header_bytes+
            sizeof(std::uint32_t)+control_bytes;

        constexpr auto activation_bytes=
            header_bytes+576*sizeof(float)+control_bytes;

        constexpr auto logits_bytes=
            header_bytes+49152*sizeof(float)+control_bytes;

        const std::array<pl::StageNeed,3> measured_needs{{
            {needs[0],token_bytes,activation_bytes},
            {needs[1],activation_bytes,activation_bytes},
            {needs[2],activation_bytes,logits_bytes}
        }};

        std::array<std::size_t,4> physical_worker{
            0,1,2,3
        };

        if (measuring) {

            for (
                std::size_t worker=0;
                worker<worker_count;
                ++worker
            ) {

                const auto revision=fr::view(
                    registry,connections[worker].device
                ).policy_revision;

                std::array<pl::Probe,5> samples{};

                std::uint64_t next_sequence=1;

                for (
                    std::size_t i=0;
                    i<samples.size();
                    ++i
                ) {

                    pulse_all();

                    samples[i]=lpr::sample(
                        *remotes[worker].peer,
                        pin,next_sequence
                    );

                    const auto& sample=samples[i];

                    std::cout
                        << "LINK_SAMPLE worker=" << worker
                        << " epoch=" << connections[worker].epoch
                        << " sample=" << i+1
                        << " rtt_us=" << sample.round_trip_us
                        << " upload_bytes=" << sample.upload_bytes
                        << " upload_us=" << sample.upload_us
                        << " download_bytes=" << sample.download_bytes
                        << " download_us=" << sample.download_us
                        << std::endl;
                }

                const auto link=pl::summarize(samples);

                fr::check(
                    link.has_value() &&
                    next_sequence==16,
                    "Live measurement aggregation failed"
                );

                pl::Profile profile{};

                profile.owner=connections[worker];
                profile.model=pin;
                profile.measured_at=fr::tick();
                profile.link=*link;

                const auto view=fr::view(
                    registry,connections[worker].device
                );

                fr::check(
                    view.policy_revision==revision &&
                    view.fresh &&
                    view.state==fl::State::idle,
                    "Link measurement policy changed"
                );

                profile.policy_revision=revision;

                profiles[worker]=profile;
                std::cout
                    << "LINK_SUMMARY worker=" << worker
                    << " epoch=" << profile.owner.epoch
                    << " measured_at=" << profile.measured_at
                    << " attempts=" << link->attempts
                    << " successful=" << link->successful
                    << " p95_us=" << link->round_trip_p95_us
                    << " jitter_us=" << link->jitter_us
                    << " upload_Bps=" << link->upload_bytes_per_second
                    << " download_Bps=" << link->download_bytes_per_second
                    << " model=" << cfg.model
                    << std::endl;
            }

            pulse_all();

            const auto before=registry.snapshot(
                fr::tick()
            );

            fr::check(
                before.fresh_connections==worker_count &&
                before.schedulable_domains==1 &&
                before.outstanding_reservations==0,
                "Incorrect measurement capacity accounting"
            );

            std::cout
                << "LIVE_MEASUREMENT_DOMAIN_COUNT: 1"
                << std::endl;

            if (
                measurement_mode=="replay" ||
                measurement_mode=="withdraw"
            ) {

                const bool withdrawn=
                    measurement_mode=="withdraw";

                if (withdrawn) {

                    policy(
                        cfg,0,false,
                        reservations_needed[0].memory_bytes
                    );
                }

                bool rejected=false;

                try {

                    remotes[0].peer->resident_operation(
                        [&](tr::TlsChannel& channel,
                            tr::Deadline deadline) {

                            // Sequence 1 is obsolete.
                            // Sequence 16 is valid but must
                            // fail after consent withdrawal.
                            channel.write_wire(
                                lp::encode(
                                    connections[0],pin,
                                    withdrawn ? 16 : 1
                                ),
                                deadline
                            );

                            lp::Record reply{};

                            channel.read_wire_exact(
                                reply,deadline
                            );

                            return true;
                        }
                    );

                } catch (const tr::Error&) {
                    rejected=true;
                }

                fr::check(
                    rejected,
                    "Forbidden live measurement accepted"
                );

                wait_child(*remotes[0].child,1);

                remotes[0].peer.reset();

                for (
                    std::size_t i=1;i<4;++i
                ) {

                    remotes[i].peer->finish();

                    wait_child(*remotes[i].child,0);

                    remotes[i].peer.reset();
                }

                const auto final=registry.snapshot(
                    fr::tick()
                );

                fr::check(
                    final.fresh_connections==0 &&
                    final.outstanding_reservations==0,
                    "Rejected probe leaked live resources"
                );

                std::cout
                    << (
                        withdrawn
                            ? "LIVE_PROBE_CONSENT_WITHDRAWAL: PASSED\n"
                            : "LIVE_PROBE_REPLAY_REJECTION: PASSED\n"
                    )
                    << "NO_MODEL_LOAD_ON_REJECTED_PROBE: PASSED\n"
                    << "ALL_RECOVERY_CHILDREN_REAPED: PASSED\n"
                    << "ALL_RECOVERY_RESERVATIONS_RELEASED: PASSED\n";

                return 0;
            }

            std::cout
                << "AUTHENTICATED_LINK_MEASUREMENTS: PASSED"
                << std::endl;
        }


        namespace cw=
            brainkoala::distributed::calibration_wire;

        const auto* calibration_setting=
            std::getenv("BK_PRIVATE_CALIBRATION_TEST");

        const std::string calibration_mode=
            calibration_setting
                ? calibration_setting
                : "none";

        fr::check(
            calibration_mode=="none" ||
            calibration_mode=="measure" ||
            calibration_mode=="replay" ||
            calibration_mode=="withdraw",
            "Invalid private calibration scenario"
        );

        fr::check(
            !measured_placement ||
            (
                calibration_mode=="measure" &&
                measurement_mode=="measure"
            ),
            "Measured placement requires actual calibration"
        );

        if (calibration_mode!="none") {

            fr::check(
                !insufficient &&
                measurement_mode=="measure",
                "Calibration requires accepted live link probes"
            );

            const bc::MemoryBudget calibration_buffers(
                32*mib
            );

            constexpr std::array<std::uint32_t,4> tokens{
                1,42,42,123
            };

            std::array<
                std::array<std::optional<bc::Tensor>,4>,
                3
            > outputs{};

            std::array<
                std::array<bp::ModelDigest,4>,
                3
            > digests{};

            std::array<std::uint64_t,4> next{
                1,1,1,1
            };

            struct Observation final {

                cw::Reply reply{};

                std::uint64_t service_us=0;

                bp::ModelDigest digest{};

                std::optional<bc::Tensor> tensor;
            };

            const auto operation=[&](
                std::size_t worker,
                const cw::Command& command,
                bool renew=true
            ) -> Observation {

                if (renew) {
                    pulse_all();
                }

                const auto resident=
                    cw::resident_command(command);

                const auto binding=rw::binding(
                    resident,resident.sequence
                );

                std::unique_ptr<bp::Frame> input;

                if (cw::executes(command.sequence)) {

                    const auto position=
                        static_cast<std::size_t>(
                            resident.argument
                        );

                    if (command.stage==0) {

                        input=bp::Frame::make_tokens(
                            binding,
                            static_cast<std::uint32_t>(
                                position
                            ),
                            std::span(tokens).subspan(
                                position,1
                            ),
                            rw::limits,
                            calibration_buffers
                        );

                    } else {

                        const auto& activation=
                            outputs[command.stage-1][position];

                        fr::check(
                            activation.has_value(),
                            "Missing calibration activation"
                        );

                        input=bp::Frame::make_tensor(
                            bp::Kind::activation,
                            binding,
                            static_cast<std::uint32_t>(
                                position
                            ),
                            *activation,
                            rw::limits,
                            calibration_buffers
                        );
                    }
                }

                return remotes[worker].peer->resident_operation(
                    [&](tr::TlsChannel& channel,
                        tr::Deadline deadline) {

                        Observation observed{};

                        const auto started=tr::Clock::now();

                        channel.write_wire(
                            cw::encode(command),
                            deadline
                        );

                        if (input) {

                            channel.send(*input,deadline);

                            const auto response=channel.receive(
                                rw::limits,
                                calibration_buffers,
                                deadline,
                                bp::Expected{
                                    command.stage==2
                                        ? bp::Kind::logits
                                        : bp::Kind::activation,
                                    binding
                                }
                            );

                            fr::check(
                                response->layout().position==
                                    resident.argument &&
                                response->layout().rows==1,
                                "Calibration output layout mismatch"
                            );

                            observed.digest=
                                digest_payload(*response);

                            observed.tensor.emplace(
                                response->decode_tensor(
                                    calibration_buffers
                                )
                            );
                        }

                        cw::Record raw{};

                        channel.read_wire_exact(
                            raw,deadline
                        );

                        observed.reply=cw::decode_reply(
                            raw,command
                        );

                        observed.service_us=
                            lpr::elapsed_us(started);

                        fr::check(
                            pl::valid_duration(
                                observed.service_us
                            ) &&
                            observed.reply.local_forward_us<=
                                observed.service_us,
                            "Invalid calibration timing envelope"
                        );

                        return observed;
                    }
                );
            };

            const auto reserve_calibration=[&](
                std::size_t worker,
                std::size_t stage
            ) {

                pulse_all();

                const auto reservation=registry.reserve(
                    connections[worker],
                    needs[stage],
                    fl::Allocation::active,
                    fr::tick()
                );

                fr::check(
                    reservation.has_value(),
                    "Calibration reservation denied"
                );

                const auto snapshot=registry.snapshot(
                    fr::tick()
                );

                fr::check(
                    snapshot.outstanding_reservations==1 &&
                    snapshot.reserved==needs[stage] &&
                    snapshot.schedulable_domains==0,
                    "Calibration shared-domain accounting failed"
                );

                return *reservation;
            };

            if (calibration_mode!="measure") {

                const auto reservation=
                    reserve_calibration(0,0);

                const cw::Command first{
                    connections[0],pin,1,0,
                    reservation.serial
                };

                const auto loaded=operation(0,first);

                fr::check(
                    loaded.reply.result==weights[0] &&
                    loaded.reply.used==weights[0],
                    "Negative calibration fixture load failed"
                );

                auto invalid=first;

                if (calibration_mode=="withdraw") {

                    policy(
                        cfg,0,false,
                        needs[0].memory_bytes
                    );

                    // The next sequence is valid, but local
                    // contributor consent has been withdrawn.
                    invalid.sequence=2;
                }

                bool rejected=false;

                try {

                    // Do not renew here: exercise the
                    // actual calibration command rejection.
                    (void)operation(0,invalid,false);

                } catch (const tr::Error&) {

                    rejected=true;
                }

                fr::check(
                    rejected &&
                    registry.snapshot(fr::tick())
                        .outstanding_reservations==1,
                    "Calibration failure did not fence resources"
                );

                std::cout
                    << "FAILED_CALIBRATION_RESERVATION_FENCED: PASSED\n";

                wait_child(*remotes[0].child,1);

                fr::check(
                    registry.confirm_stopped(reservation),
                    "Failed calibration child cleanup unconfirmed"
                );

                remotes[0].peer.reset();

                for (std::size_t i=1;i<4;++i) {

                    remotes[i].peer->finish();

                    wait_child(*remotes[i].child,0);

                    remotes[i].peer.reset();
                }

                const auto final=registry.snapshot(
                    fr::tick()
                );

                fr::check(
                    final.outstanding_reservations==0 &&
                    final.reserved==fl::Resources{} &&
                    final.fresh_connections==0,
                    "Negative calibration cleanup leaked resources"
                );

                std::cout
                    << (
                        calibration_mode=="withdraw"
                            ? "LIVE_CALIBRATION_WITHDRAWAL: PASSED\n"
                            : "LIVE_CALIBRATION_REPLAY_REJECTION: PASSED\n"
                    )
                    << "ALL_RECOVERY_RESERVATIONS_RELEASED: PASSED\n"
                    << "ALL_RECOVERY_CHILDREN_REAPED: PASSED\n";

                return 0;
            }

            const auto round=[&](
                std::size_t worker,
                std::size_t stage
            ) {

                const auto reservation=
                    reserve_calibration(worker,stage);

                std::array<std::uint64_t,3> service_samples{};

                for (std::uint64_t phase=1;
                     phase<=cw::round_commands;
                     ++phase) {

                    const cw::Command command{
                        connections[worker],
                        pin,
                        next[worker],
                        stage,
                        reservation.serial
                    };

                    fr::check(
                        cw::phase(command.sequence)==phase,
                        "Controller calibration sequence mismatch"
                    );

                    auto observed=operation(worker,command);

                    ++next[worker];

                    if (phase==1 || phase==7) {

                        fr::check(
                            observed.reply.used==weights[stage],
                            "Unexpected calibration weight allocation"
                        );

                        if (phase==1) {

                            fr::check(
                                observed.reply.result==weights[stage],
                                "Incorrect calibrated partition"
                            );
                        }
                    }

                    if (cw::executes(command.sequence)) {

                        const auto position=
                            static_cast<std::size_t>(phase-3);

                        fr::check(
                            observed.tensor.has_value(),
                            "Calibration returned no neural output"
                        );

                        if (worker==stage) {

                            outputs[stage][position].emplace(
                                std::move(*observed.tensor)
                            );

                            digests[stage][position]=
                                observed.digest;

                        } else {

                            fr::check(
                                outputs[stage][position].has_value() &&
                                observed.digest==
                                    digests[stage][position],
                                "Alternative worker output mismatch"
                            );

                            std::cout
                                << "CALIBRATION_ALTERNATIVE_EXACT worker="
                                << worker
                                << " stage=" << stage
                                << " position=" << position
                                << std::endl;
                        }

                        if (phase>=4) {

                            service_samples[phase-4]=
                                observed.service_us;
                        }

                        std::cout
                            << "CALIBRATION_SAMPLE worker=" << worker
                            << " stage=" << stage
                            << " epoch=" << command.owner.epoch
                            << " sequence=" << command.sequence
                            << " position=" << position
                            << " warmup=" << (phase==3)
                            << " local_us="
                            << observed.reply.local_forward_us
                            << " service_us="
                            << observed.service_us
                            << std::endl;
                    }

                    if (phase==8) {

                        fr::check(
                            observed.reply.used==0 &&
                            observed.reply.result==0,
                            "Calibration retained temporary resources"
                        );
                    }
                }

                // Private trusted test workers have returned
                // a validated zero-allocation unload response.
                // This is not a production remote cleanup proof.
                fr::check(
                    registry.confirm_stopped(reservation) &&
                    registry.snapshot(fr::tick())
                        .outstanding_reservations==0,
                    "Calibration reservation release failed"
                );

                const auto measured_at=fr::tick();

                if (measured_placement) {

                    const auto view=registry.device(
                        connections[worker].device,
                        measured_at
                    );

                    fr::check(
                        view &&
                        pl::record_calibration(
                            profiles[worker],
                            *view,
                            stage,
                            {
                                measured_needs[stage],
                                measured_at,
                                service_samples
                            }
                        ),
                        "Cannot retain compatible calibration profile"
                    );
                }

                std::cout
                    << "CALIBRATION_ROUND worker=" << worker
                    << " stage=" << stage
                    << " epoch=" << connections[worker].epoch
                    << " measured_at=" << measured_at
                    << " service_p95_us="
                    << *std::max_element(
                        service_samples.begin(),
                        service_samples.end()
                    )
                    << " reservation=" << reservation.serial
                    << std::endl;
            };

            // Actual cooperative execution of the pinned
            // model, using a fixed non-user calibration input.
            round(0,0);
            round(1,1);
            round(2,2);

            // Same partition, same input, different worker.
            if (worker_count==4) {
                round(3,spare_stage);
            }

            // Demonstrate a second compatible partition
            // on an already calibrated authenticated epoch.
            round(0,1);

            {
                std::ofstream out(
                    cfg.output/"calibration.f32",
                    std::ios::binary
                );

                fr::check(
                    bool(out),
                    "Cannot create calibration reference output"
                );

                for (const auto& value:outputs[2]) {

                    fr::check(
                        value.has_value() &&
                        value->values().size()==49152,
                        "Invalid calibration logit count"
                    );

                    out.write(
                        reinterpret_cast<const char*>(
                            value->values().data()
                        ),
                        static_cast<std::streamsize>(
                            value->values().size()*sizeof(float)
                        )
                    );
                }

                out.close();

                fr::check(
                    bool(out),
                    "Calibration reference output write failed"
                );
            }

            for (auto& stage:outputs) {

                for (auto& value:stage) {
                    value.reset();
                }
            }

            pulse_all();

            const auto final=registry.snapshot(
                fr::tick()
            );

            fr::check(
                calibration_buffers.snapshot().used_bytes==0 &&
                final.outstanding_reservations==0 &&
                final.reserved==fl::Resources{} &&
                final.fresh_connections==worker_count &&
                final.schedulable_domains==1,
                "Pre-admission calibration cleanup incomplete"
            );

            std::cout
                << "CALIBRATION_SHARED_DOMAIN_COUNT: 1\n"
                << "CALIBRATION_TEMPORARY_RESOURCES_RELEASED: PASSED\n"
                << "CALIBRATION_PRE_ADMISSION: PASSED\n";
        }

        std::size_t selected_count=4;

        std::optional<std::vector<fl::Reservation>> group;

        if (!measured_placement) {

            group=registry.reserve_group(
                connections,reservations_needed,
                fr::tick(),roles
            );

        } else {

            pulse_all();

            pl::Request request{};

            request.model=pin;
            request.stages=measured_needs;
            request.protected_stage=spare_stage;

            request.basis=
                pl::CostBasis::acknowledged_service;

            request.domain_mode=
                pl::DomainMode::private_shared;

            request.require_standby=
                placement_mode=="protected" ||
                placement_mode=="stale";

            // Explicit private test-policy limits.
            // These are not production latency objectives.
            request.max_age_seconds=60;
            request.max_step_us=5000000;

            if (placement_mode=="alternative") {

                policy(
                    cfg,1,false,
                    needs[1].memory_bytes
                );

                pulse_all();

                const auto withdrawn=fr::view(
                    registry,connections[1].device
                );

                fr::check(
                    withdrawn.fresh &&
                    !withdrawn.offer.enabled &&
                    withdrawn.policy_revision!=
                        profiles[1].policy_revision,
                    "Live consent revision did not change"
                );

                std::cout
                    << "LIVE_CONSENT_REVISION_CHANGED: PASSED\n";
            }

            const auto pool=
                std::span(profiles).first(worker_count);

            auto strict=request;

            strict.domain_mode=pl::DomainMode::distinct;

            fr::check(
                !pl::choose(
                    registry,pool,strict,fr::tick()
                ),
                "Shared VPS workers counted as independent domains"
            );

            std::cout
                << "LIVE_DISTINCT_DOMAIN_REJECTION: PASSED\n";

            if (!request.require_standby) {

                auto protected_request=request;
                protected_request.require_standby=true;

                fr::check(
                    !pl::choose(
                        registry,pool,
                        protected_request,fr::tick()
                    ),
                    "Unavailable redundancy was implicitly accepted"
                );

                std::cout
                    << "LIVE_NO_IMPLICIT_REDUNDANCY: PASSED\n";
            }

            const auto initial=pl::choose(
                registry,pool,request,fr::tick()
            );

            fr::check(
                initial.has_value(),
                "No compatible measured plan"
            );

            if (placement_mode=="stale") {

                // Allow real monotonic time to advance.
                std::this_thread::sleep_for(3s);

                pulse_all();

                request.max_age_seconds=1;

                fr::check(
                    !pl::choose(
                        registry,pool,request,fr::tick()
                    ) &&
                    registry.snapshot(fr::tick())
                        .outstanding_reservations==0,
                    "Expired live profiles admitted"
                );

                for (auto& remote:remotes) {

                    if (!remote.peer) continue;

                    remote.peer->finish();

                    wait_child(*remote.child,0);

                    remote.peer.reset();
                }

                const auto final=registry.snapshot(
                    fr::tick()
                );

                fr::check(
                    final.fresh_connections==0 &&
                    final.reserved==fl::Resources{} &&
                    final.outstanding_reservations==0,
                    "Expired profile cleanup failed"
                );

                std::cout
                    << "LIVE_STALE_PROFILE_REJECTION: PASSED\n"
                    << "ALL_RECOVERY_RESERVATIONS_RELEASED: PASSED\n"
                    << "ALL_RECOVERY_CHILDREN_REAPED: PASSED\n";

                return 0;
            }

            // New real heartbeats invalidate the old plan
            // without invalidating unchanged-policy profiles.
            pulse_all();

            fr::check(
                !pl::admit(
                    registry,*initial,fr::tick()
                ) &&
                registry.snapshot(fr::tick())
                    .outstanding_reservations==0,
                "Live obsolete plan admitted"
            );

            std::cout
                << "LIVE_HEARTBEAT_PLAN_FENCING: PASSED\n";

            const auto selected=pl::choose(
                registry,pool,request,fr::tick()
            );

            fr::check(
                selected.has_value(),
                "Measured plan refresh failed"
            );

            group=pl::admit(
                registry,*selected,fr::tick()
            );

            selected_count=selected->count;

            fr::check(
                group &&
                group->size()==selected_count &&
                selected_count==
                    (request.require_standby ? 4U : 3U),
                "Atomic measured admission failed"
            );

            std::array<Remote,4> routed{};

            std::array<bool,4> used{};

            for (
                std::size_t n=0;
                n<selected_count;
                ++n
            ) {

                const auto& slot=selected->slots[n];

                std::size_t worker=worker_count;

                for (
                    std::size_t i=0;
                    i<worker_count;
                    ++i
                ) {

                    if (connections[i]==slot.owner) {
                        worker=i;
                        break;
                    }
                }

                fr::check(
                    worker<worker_count &&
                    !used[worker] &&
                    (*group)[n].owner==slot.owner &&
                    (*group)[n].resources==slot.resources &&
                    (*group)[n].allocation==slot.allocation &&
                    slot.domain==
                        roster[0].enrollment.domain,
                    "Measured route binding mismatch"
                );

                if (
                    placement_mode=="alternative" &&
                    slot.stage==1
                ) {

                    fr::check(
                        worker==3,
                        "Withdrawn primary was selected"
                    );
                }

                const auto& observed=
                    profiles[worker].calibration[slot.stage];

                fr::check(
                    observed.has_value(),
                    "Selected route lacks calibration"
                );

                std::cout
                    << "MEASURED_ROUTE slot=" << n
                    << " worker=" << worker
                    << " stage=" << slot.stage
                    << " estimated_us=" << slot.estimated_us
                    << " service_max_us="
                    << *std::max_element(
                        observed->service_us.begin(),
                        observed->service_us.end()
                    )
                    << " input_bytes="
                    << measured_needs[slot.stage].input_bytes
                    << " output_bytes="
                    << measured_needs[slot.stage].output_bytes
                    << std::endl;

                used[worker]=true;

                physical_worker[n]=worker;

                routed[n]=std::move(remotes[worker]);
            }

            // Every unselected worker is stopped before
            // inference. It receives no resident model load.
            for (
                std::size_t i=0;
                i<worker_count;
                ++i
            ) {

                if (used[i]) continue;

                fr::check(
                    bool(remotes[i].peer),
                    "Missing unselected worker"
                );

                remotes[i].peer->finish();

                wait_child(*remotes[i].child,0);

                remotes[i].peer.reset();

                std::cout
                    << "UNSELECTED_WORKER_REAPED worker="
                    << i << std::endl;
            }

            // Logical controller slots now refer exclusively
            // to actual workers selected by measured admission.
            remotes=std::move(routed);

            std::cout
                << "MEASURED_PLAN count=" << selected_count
                << " primary_us="
                << selected->estimated_step_us
                << " replacement_us="
                << selected->estimated_replacement_step_us
                << " physical_domains=1"
                << std::endl;

            std::cout
                << "LIVE_MEASURED_ADMISSION: PASSED\n";

            if (placement_mode=="alternative") {

                std::cout
                    << "LIVE_ALTERNATIVE_SELECTION: PASSED\n";
            }
        }

        if (insufficient) {

            fr::check(
                !group &&
                registry.snapshot(fr::tick())
                    .outstanding_reservations==0,
                "Insufficient standby capacity admitted"
            );

            for (auto& remote:remotes) {

                remote.peer->finish();
                wait_child(*remote.child,0);
                remote.peer.reset();
            }

            fr::check(
                registry.snapshot(fr::tick()).fresh_connections==0,
                "Insufficient case leaked connections"
            );

            std::cout
                << "INSUFFICIENT_STANDBY_ADMISSION_REJECTED: PASSED\n"
                << "NO_MODEL_LOAD_ON_REJECTED_ADMISSION: PASSED\n"
                << "ALL_RECOVERY_RESERVATIONS_RELEASED: PASSED\n";

            return 0;
        }

        fr::check(
            group && group->size()==selected_count,
            "Prepared standby group reservation failed"
        );

        auto reservations=*group;

        const auto reserved=registry.snapshot(fr::tick());

        const auto expected_memory=
            832*mib+
            (
                selected_count==4
                    ? needs[spare_stage].memory_bytes
                    : 0
            );

        fr::check(
            reserved.outstanding_reservations==selected_count &&
            reserved.reserved==
                fl::Resources{
                    expected_memory,
                    static_cast<std::uint64_t>(selected_count)
                } &&
            reserved.schedulable==fl::Resources{} &&
            (
                selected_count==3 ||
                reservations[3].allocation==fl::Allocation::standby
            ),
            "Prepared standby resource accounting failed"
        );

        const auto perform=[&](
            std::size_t worker,
            const rw::Command& command
        ) {

            pulse_all();

            const auto reply=remotes[worker].perform(command);

            fr::check(
                reply.used<=reservations_needed[worker].memory_bytes,
                "Worker exceeded reserved payload memory"
            );

            return reply;
        };

        for (std::size_t i=0;i<selected_count;++i) {

            const auto stage=i==3 ? spare_stage : i;

            auto command=remotes[i].command(rw::Kind::load,pin);

            command.argument=stage;
            command.extra=reservations_needed[i].memory_bytes;

            const auto reply=perform(i,command);

            fr::check(
                !reply.denied &&
                reply.result==weights[stage] &&
                reply.used==weights[stage],
                "Incorrect preloaded model partition"
            );
        }

        if (selected_count==4) {

            std::cout
                << "FOUR_RESIDENT_PARTITIONS_LOADED: PASSED\n"
                << "PREPARED_STANDBY_READY stage=" << spare_stage
                << " bytes=" << remotes[3].used
                << " reserved=" << expected_memory
                << std::endl;

        } else {

            std::cout
                << "THREE_RESIDENT_PARTITIONS_LOADED: PASSED\n"
                << "EXPLICIT_NO_PREPARED_STANDBY: PASSED\n";
        }

        std::array<std::size_t,3> route{0,1,2};

        const bc::MemoryBudget buffers(32*mib);

        const auto open_stage=[&](
            Live& live,std::size_t stage,std::size_t worker
        ) {

            auto command=remotes[worker].command(
                rw::Kind::open,pin
            );

            command.request=live.session.request;
            command.session=live.session.session;
            command.argument=128;

            const auto reply=perform(worker,command);

            fr::check(
                !reply.denied && reply.result>0,
                "Resident recovery session open failed"
            );

            live.session.serial[stage]=reply.result;
        };

        const auto open=[&](Live& live) {

            for (std::size_t stage=0;stage<3;++stage) {
                open_stage(live,stage,route[stage]);
            }

            live.opened=true;
        };

        const auto run_stage=[&](
            Live& live,
            std::size_t stage,
            std::size_t worker,
            const bp::Frame& retained,
            std::optional<bp::ModelDigest>* observed=nullptr
        ) -> Result {

            pulse_all();

            auto command=remotes[worker].command(
                rw::Kind::execute,pin
            );

            command.request=live.session.request;
            command.session=live.session.session;
            command.serial=live.session.serial[stage];
            command.argument=retained.layout().position;
            command.extra=retained.layout().rows;

            const auto binding=rw::binding(
                command,command.sequence
            );

            return remotes[worker].peer->resident_operation(
                [&](tr::TlsChannel& channel,tr::Deadline deadline) {

                    const auto input=replay::rebind_input(
                        retained,binding,buffers
                    );

                    const auto service_started=
                        tr::Clock::now();

                    channel.write_wire(rw::encode(command),deadline);

                    channel.send(*input,deadline);

                    const auto response=channel.receive(
                        rw::limits,buffers,deadline,
                        bp::Expected{
                            stage==2
                                ? bp::Kind::logits
                                : bp::Kind::activation,
                            binding
                        }
                    );

                    fr::check(
                        response->layout().position==command.argument &&
                        response->layout().rows==command.extra,
                        "Recovered output layout mismatch"
                    );

                    // Retain a validated output fingerprint
                    // even if its acknowledgement is lost.
                    const auto fingerprint=digest_payload(*response);

                    if (observed) {
                        *observed=fingerprint;
                    }

                    rw::Record raw{};

                    channel.read_wire_exact(raw,deadline);

                    const auto reply=rw::decode_reply(raw,command);

                    fr::check(
                        !reply.denied &&
                        reply.result==
                            command.argument+command.extra &&
                        reply.used<=
                            reservations_needed[worker].memory_bytes,
                        "Resident recovery acknowledgement failed"
                    );

                    remotes[worker].used=reply.used;

                    if (measuring) {

                        std::cout
                            << "PARTITION_SERVICE worker="
                            << physical_worker[worker]
                            << " stage=" << stage
                            << " serial=" << command.serial
                            << " position=" << command.argument
                            << " rows=" << command.extra
                            << " elapsed_us="
                            << lpr::elapsed_us(service_started)
                            << std::endl;
                    }

                    return Result{
                        response->decode_tensor(buffers),
                        fingerprint
                    };
                }
            );
        };

        Live a(1,pin);
        Live b(2,pin);
        Live c(3,pin);

        bool promoted=false;
        std::size_t total_replayed=0;

        const auto recover=[&](std::size_t stage) {

            fr::check(
                selected_count==4 &&
                !promoted &&
                stage<3 &&
                stage==spare_stage &&
                !fr::view(
                    registry,reservations[stage].owner.device
                ).fresh &&
                route[stage]==stage &&
                remotes[3].peer &&
                remotes[3].used==weights[stage] &&
                registry.snapshot(fr::tick())
                    .outstanding_reservations==4,
                "No compatible prepared standby"
            );

            std::cout
                << "PRIMARY_DISCONNECT_DETECTED stage=" << stage
                << std::endl;

            wait_child(*remotes[stage].child,137);

            fr::check(
                registry.confirm_stopped(reservations[stage]),
                "Failed worker cleanup was not confirmed"
            );

            remotes[stage].peer.reset();

            pulse_all();

            const auto old_standby=reservations[3];

            const auto active=registry.promote_standby(
                old_standby,fr::tick()
            );

            fr::check(
                active &&
                active->resources==old_standby.resources &&
                active->serial!=old_standby.serial &&
                !registry.confirm_stopped(old_standby),
                "Standby promotion or fencing failed"
            );

            reservations[3]=*active;

            route[stage]=3;

            promoted=true;

            std::cout
                << "PRELOADED_STANDBY_PROMOTED stage=" << stage
                << std::endl;

            std::size_t replayed=0;
            std::size_t expected_replayed=0;
            std::size_t active_sessions=0;

            for (Live* live:{&a,&b,&c}) {

                if (!live->opened) continue;

                ++active_sessions;
                expected_replayed+=live->history[stage].size();

                open_stage(*live,stage,3);

                auto& history=live->history[stage];

                fr::check(
                    history.position()==live->committed,
                    "Recovery journal position mismatch"
                );

                for (std::size_t index=0;
                     index<history.size();
                     ++index) {

                    const auto& entry=history.at(index);

                    const auto result=run_stage(
                        *live,stage,3,*entry.input
                    );

                    history.verify(index,result.digest);

                    ++replayed;

                    std::cout
                        << "REPLAY_VERIFIED session=" << live->identity
                        << " stage=" << stage
                        << " position="
                        << entry.input->layout().position
                        << std::endl;
                }
            }

            fr::check(
                replayed==expected_replayed &&
                active_sessions>0,
                "Replay changed logical committed progress"
            );

            total_replayed+=replayed;

            if (active_sessions==2) {
                std::cout
                    << "TWO_ACTIVE_SESSIONS_RECOVERED: PASSED\n";
            }

            std::cout
                << "HEALTHY_PARTITIONS_NOT_REPLAYED: PASSED\n";
        };

        const auto execute_batch=[&](
            Live& live,
            std::span<const std::uint32_t> tokens,
            std::ofstream* output
        ) -> bc::Tensor {

            fr::check(
                live.opened &&
                !tokens.empty() &&
                tokens.size()<=8 &&
                tokens.size()<=128-live.committed,
                "Invalid resident pipeline batch"
            );

            const auto position=live.committed;

            auto binding=logical_binding(live.session,pin);

            binding.sequence=position+1;

            std::array<std::unique_ptr<bp::Frame>,3> pending;

            std::array<bp::ModelDigest,3> fingerprints{};

            std::optional<bc::Tensor> activation;

            for (std::size_t stage=0;stage<3;++stage) {

                if (stage==0) {

                    pending[stage]=bp::Frame::make_tokens(
                        binding,position,tokens,rw::limits,buffers
                    );

                } else {

                    fr::check(
                        activation.has_value(),
                        "Missing resident activation"
                    );

                    pending[stage]=bp::Frame::make_tensor(
                        bp::Kind::activation,binding,position,
                        *activation,rw::limits,buffers
                    );
                }

                std::optional<bp::ModelDigest> observed;

                auto result=[&]() -> Result {

                    try {

                        return run_stage(
                            live,stage,route[stage],
                            *pending[stage],&observed
                        );

                    } catch (const tr::Error& error) {

                        const auto reason=error.reason();

                        if (
                            reason!=tr::Failure::tls &&
                            reason!=tr::Failure::io &&
                            reason!=tr::Failure::peer_closed &&
                            reason!=tr::Failure::deadline
                        ) {
                            throw;
                        }

                        // Authentication and malformed protocol
                        // failures are not retried. Recover only
                        // an eligible failed connection.
                        fr::check(
                            !promoted &&
                            stage==spare_stage &&
                            route[stage]==stage,
                            "No compatible prepared replacement"
                        );

                        std::cout
                            << "INFLIGHT_FAILURE stage=" << stage
                            << " position=" << position
                            << " completed_upstream_stages=" << stage
                            << " output_received="
                            << observed.has_value()
                            << std::endl;

                        recover(stage);

                        // Earlier stages have already completed
                        // this pending operation. Do not execute
                        // them again or advance logical progress.
                        auto retried=run_stage(
                            live,stage,route[stage],
                            *pending[stage]
                        );

                        if (observed) {

                            fr::check(
                                *observed==retried.digest,
                                "Unacknowledged output changed"
                            );

                            std::cout
                                << "UNACKNOWLEDGED_OUTPUT_DIGEST_MATCHED"
                                << std::endl;
                        }

                        std::cout
                            << "PENDING_STAGE_RETRIED stage=" << stage
                            << " position=" << position
                            << std::endl;

                        return retried;
                    }
                }();

                fingerprints[stage]=result.digest;

                activation.emplace(std::move(result.output));
            }

            fr::check(
                activation &&
                activation->values().size()==tokens.size()*49152,
                "Invalid final model output"
            );

            // Validate every pending entry before committing
            // any journal or publishing the logical result.
            for (std::size_t stage=0;stage<3;++stage) {

                live.history[stage].validate(
                    *pending[stage],fingerprints[stage]
                );
            }

            for (std::size_t stage=0;stage<3;++stage) {

                live.history[stage].append(
                    std::move(pending[stage]),
                    fingerprints[stage]
                );
            }

            if (output) {

                output->write(
                    reinterpret_cast<const char*>(
                        activation->values().data()
                    ),
                    static_cast<std::streamsize>(
                        activation->values().size()*sizeof(float)
                    )
                );

                fr::check(
                    bool(*output),"Logical output write failed"
                );
            }

            live.committed+=
                static_cast<std::uint32_t>(tokens.size());

            std::cout
                << "COMMIT_BATCH session=" << live.identity
                << " position=" << position
                << " rows=" << tokens.size()
                << std::endl;

            for (std::size_t row=0;row<tokens.size();++row) {

                std::cout
                    << "COMMIT session=" << live.identity
                    << " position=" << position+row
                    << std::endl;
            }

            return std::move(*activation);
        };

        const auto execute=[&](
            Live& live,
            std::uint32_t token,
            std::ofstream& output
        ) {

            const std::array<std::uint32_t,1> ids{token};

            (void)execute_batch(live,ids,&output);
        };

        const auto close=[&](Live& live) {

            for (std::size_t stage=0;stage<3;++stage) {

                const auto worker=route[stage];

                auto command=remotes[worker].command(
                    rw::Kind::close,pin
                );

                command.request=live.session.request;
                command.session=live.session.session;
                command.serial=live.session.serial[stage];

                const auto reply=perform(worker,command);

                fr::check(
                    !reply.denied && reply.result==0,
                    "Recovered session close failed"
                );

                live.history[stage].clear();
            }

            live.opened=false;
        };

        if (chat_mode) {

            const bc::SamplingConfig sampling=
                sampled
                    ? bc::SamplingConfig{0.8,8,1.0}
                    : bc::SamplingConfig{};

            const std::size_t maximum=sampled ? 6 : 24;

            rg::Session first(
                buffers,sampling,sampled ? 7 : 0,
                maximum,tokenizer->eos_token_id()
            );

            rg::Session second(
                buffers,sampling,sampled ? 19 : 0,
                maximum,tokenizer->eos_token_id()
            );

            const std::array<Live*,2> live{&a,&b};

            const std::array<rg::Session*,2> generation{
                &first,&second
            };

            open(a);
            open(b);

            // Match the independently accepted prefill
            // chunk sizes rather than changing numerical
            // execution during this recovery milestone.
            for (std::size_t i=0;i<2;++i) {

                std::cout
                    << "CHAT_INPUT session=" << i+1;

                for (auto token:prompts[i]) {
                    std::cout << ' ' << token;
                }

                std::cout << std::endl;

                std::optional<bc::Tensor> logits;

                const std::span<const std::uint32_t> prompt(
                    prompts[i]
                );

                for (
                    std::size_t pos=0;
                    pos<prompt.size();
                    pos+=8
                ) {

                    const auto rows=std::min(
                        std::size_t{8},prompt.size()-pos
                    );

                    logits.emplace(
                        execute_batch(
                            *live[i],
                            prompt.subspan(pos,rows),
                            nullptr
                        )
                    );
                }

                fr::check(
                    logits.has_value(),
                    "Missing completed prefill"
                );

                generation[i]->prime(
                    prompt.size(),std::move(*logits)
                );
            }

            std::cout
                << "TWO_NATIVE_CHAT_SESSIONS_READY: PASSED"
                << std::endl;

            // Interleave token operations on the same
            // resident weights and separate session caches.
            while (first.ready() || second.ready()) {

                for (std::size_t i=0;i<2;++i) {

                    auto& current=*generation[i];

                    if (!current.ready()) continue;

                    const auto before=current.sampler_state();

                    const auto count=current.output().size();

                    const auto position=current.position();

                    const auto event=current.next(
                        [&](std::span<const std::uint32_t> ids) {

                            auto result=execute_batch(
                                *live[i],ids,nullptr
                            );

                            fr::check(
                                current.sampler_state()==before &&
                                current.output().size()==count &&
                                current.position()==position,
                                "Premature generation commitment"
                            );

                            return result;
                        }
                    );

                    fr::check(
                        current.position()==live[i]->committed &&
                        current.output().size()==count+1 &&
                        event.index==count &&
                        event.position==position,
                        "Generation and pipeline progress diverged"
                    );

                    std::cout
                        << "CHAT_TOKEN session=" << i+1
                        << " index=" << event.index
                        << " position=" << event.position
                        << " token=" << event.token
                        << " before=" << event.sampler_before
                        << " after=" << event.sampler_after
                        << std::endl;

                    if (
                        cancel_chat &&
                        i==0 &&
                        current.output().size()==3
                    ) {

                        fr::check(
                            promoted && second.ready(),
                            "Cancellation isolation fixture failed"
                        );

                        current.cancel();

                        std::cout
                            << "CHAT_CANCEL session=1 output=3"
                            << std::endl;
                    }

                    if (!current.ready()) {

                        close(*live[i]);

                        std::cout
                            << "CHAT_SESSION_CLOSED session=" << i+1
                            << " stop=" << current.status()
                            << std::endl;
                    }
                }
            }

            fr::check(
                promoted==fault &&
                !a.opened &&
                !b.opened,
                "Native chat recovery or cleanup incomplete"
            );

            if (cancel_chat) {

                fr::check(
                    first.status()=="cancelled" &&
                    first.output().size()==3 &&
                    second.status()=="eos",
                    "Independent cancellation failed"
                );

                std::cout
                    << "NATIVE_CHAT_CANCELLATION_ISOLATION: PASSED\n";
            }

            for (std::size_t i=0;i<2;++i) {

                const auto& current=*generation[i];

                std::cout
                    << "CHAT_OUTPUT session=" << i+1;

                for (auto token:current.output()) {
                    std::cout << ' ' << token;
                }

                std::cout << '\n';

                const auto response=tokenizer->decode(
                    current.output(),true
                );

                std::cout
                    << "CHAT_RESULT session=" << i+1
                    << " stop=" << current.status()
                    << " input=" << current.input_count()
                    << " output=" << current.output().size()
                    << " position=" << current.position()
                    << " sampler=" << current.sampler_state()
                    << " response_hex=" << response_hex(response)
                    << std::endl;
            }

            std::cout
                << "NATIVE_RESIDENT_CHAT: PASSED"
                << std::endl;
        } else {
            std::ofstream a_file(
                cfg.output/"a.f32",std::ios::binary
            );

            std::ofstream b_file(
                cfg.output/"b.f32",std::ios::binary
            );

            std::ofstream c_file(
                cfg.output/"c.f32",std::ios::binary
            );

            fr::check(
                bool(a_file) && bool(b_file) && bool(c_file),
                "Cannot create recovery output"
            );

            const std::array<std::uint32_t,8> a_tokens{
                1,42,42,123,49151,7,198,123
            };

            const std::array<std::uint32_t,3> b_tokens{
                1,42,123
            };


            open(a);
            open(b);

            for (std::size_t i=0;i<2;++i) {

                execute(a,a_tokens[i],a_file);
                execute(b,b_tokens[i],b_file);
            }

            if (fault && !inflight) {

                // Inject an actual abrupt process disconnect.
                // No host process outside this test is signalled.
                remotes[spare_stage].child->disconnect();
            }

            // Detect failure from the real authenticated
            // connection at a committed execution boundary.
            const auto lost=scan();

            if (lost) recover(*lost);

            execute(a,a_tokens[2],a_file);

            fr::check(
                promoted==fault,
                "Unexpected failure or missing recovery"
            );
            execute(b,b_tokens[2],b_file);

            close(b);

            for (std::size_t i=3;i<a_tokens.size();++i) {
                execute(a,a_tokens[i],a_file);
            }

            close(a);

            open(c);

            for (const auto token:a_tokens) {
                execute(c,token,c_file);
            }

            close(c);

            a_file.close();
            b_file.close();
            c_file.close();

            fr::check(
                bool(a_file) && bool(b_file) && bool(c_file),
                "Recovery output close failed"
            );
        }


        for (std::size_t stage=0;stage<3;++stage) {

            fr::check(
                remotes[route[stage]].used==weights[stage],
                "Recovered session cleanup leaked cache memory"
            );
        }

        fr::check(
            buffers.snapshot().used_bytes==0,
            "Recovery journal or controller buffers leaked"
        );



        for (std::size_t i=0;i<4;++i) {

            if (!remotes[i].peer) continue;

            auto command=remotes[i].command(
                rw::Kind::unload,pin
            );

            const auto reply=perform(i,command);

            fr::check(
                !reply.denied &&
                reply.used==0 &&
                registry.confirm_stopped(reservations[i]),
                "Recovery resource cleanup failed"
            );
        }

        pulse_all();

        for (auto& remote:remotes) {

            if (!remote.peer) continue;

            remote.peer->finish();
            wait_child(*remote.child,0);
            remote.peer.reset();
        }

        const auto final=registry.snapshot(fr::tick());

        fr::check(
            final.fresh_connections==0 &&
            final.outstanding_reservations==0 &&
            final.reserved==fl::Resources{},
            "Recovery fleet cleanup incomplete"
        );

        for (const auto& remote:remotes) {

            fr::check(
                !remote.child || !remote.child->running(),
                "Unreaped recovery worker"
            );
        }

        std::cout
            << "RECOVERY_SUMMARY replacements="
            << (promoted ? 1 : 0)
            << " replayed_batches=" << total_replayed
            << " committed_positions="
            << a.committed+b.committed+c.committed
            << std::endl;

        if (!promoted && selected_count==4) {

            std::cout
                << "UNUSED_PRELOADED_STANDBY_RELEASED: PASSED\n";
        }

        std::cout
            << "ALL_RECOVERY_RESERVATIONS_RELEASED: PASSED\n"
            << "ALL_RECOVERY_CHILDREN_REAPED: PASSED\n"
            << "RESIDENT_RECOVERY_ACCEPTANCE: PASSED\n";

        return 0;

    } catch (const std::exception& error) {

        std::cerr << "FAIL: " << error.what() << '\n';

        return 1;
    }
}
