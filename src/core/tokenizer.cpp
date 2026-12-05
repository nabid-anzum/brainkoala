#include "brainkoala/core/tokenizer.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <fstream>
#include <limits>
#include <queue>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace brainkoala::core {
namespace {

using Json = nlohmann::json;
using Id = std::uint32_t;

struct Scalar final {
    std::uint32_t cp;
    std::size_t size;
    bool valid;
};

Scalar read_scalar(std::string_view text,
                   std::size_t offset) {
    const auto first =
        static_cast<unsigned char>(text[offset]);

    if (first < 0x80U) {
        return {first,1,true};
    }

    std::size_t length = 0;
    std::uint32_t cp = 0;
    unsigned second_min = 0x80U;
    unsigned second_max = 0xBFU;

    if (first >= 0xC2U && first <= 0xDFU) {
        length = 2;
        cp = first & 0x1FU;
    } else if (first >= 0xE0U && first <= 0xEFU) {
        length = 3;
        cp = first & 0x0FU;
        if (first == 0xE0U) second_min = 0xA0U;
        if (first == 0xEDU) second_max = 0x9FU;
    } else if (first >= 0xF0U && first <= 0xF4U) {
        length = 4;
        cp = first & 0x07U;
        if (first == 0xF0U) second_min = 0x90U;
        if (first == 0xF4U) second_max = 0x8FU;
    } else {
        return {0,1,false};
    }

    for (std::size_t i = 1; i < length; ++i) {
        if (offset + i >= text.size()) {
            return {0,i,false};
        }

        const auto next =
            static_cast<unsigned char>(text[offset+i]);

        const unsigned lo = i == 1 ? second_min : 0x80U;
        const unsigned hi = i == 1 ? second_max : 0xBFU;

        if (next < lo || next > hi) {
            return {0,i,false};
        }

        cp = (cp << 6U) | (next & 0x3FU);
    }

    return {cp,length,true};
}

void validate_utf8(std::string_view text) {
    for (std::size_t i = 0; i < text.size();) {
        const auto s = read_scalar(text,i);

        if (!s.valid) {
            throw std::invalid_argument("Invalid UTF-8");
        }

        i += s.size;
    }
}

std::string utf8_lossy(std::string_view text) {
    std::string result;

    for (std::size_t i = 0; i < text.size();) {
        const auto s = read_scalar(text,i);

        const std::string_view piece = s.valid
            ? text.substr(i,s.size)
            : std::string_view("\xEF\xBF\xBD",3);

        if (piece.size() >
            ByteLevelTokenizer::max_decoded_bytes -
            result.size()) {
            throw std::length_error("Decoded text too large");
        }

        result.append(piece);
        i += s.size;
    }

    return result;
}

std::string small_utf8(unsigned cp) {
    std::string result;

    if (cp < 128U) {
        result.push_back(static_cast<char>(cp));
    } else {
        result.push_back(
            static_cast<char>(0xC0U | (cp >> 6U))
        );
        result.push_back(
            static_cast<char>(0x80U | (cp & 0x3FU))
        );
    }

    return result;
}

struct UnicodeRange final {
    std::uint32_t first;
    std::uint32_t last;
    unsigned flags;
};

#include "tokenizer_unicode.inc"

unsigned unicode_flags(std::uint32_t cp) {
    const auto* begin = std::begin(unicode_ranges);
    const auto* end = std::end(unicode_ranges);

    const auto* found = std::lower_bound(
        begin,end,cp,
        [](const UnicodeRange& r,std::uint32_t value) {
            return r.last < value;
        }
    );

    if (found != end && found->first <= cp) {
        return found->flags;
    }

    return 0;
}

unsigned category(unsigned flags) {
    if ((flags & 1U) != 0U) return 1U;
    if ((flags & 2U) != 0U) return 2U;
    if ((flags & 4U) != 0U) return 4U;
    return 3U;
}

struct Character final {
    std::uint32_t cp;
    std::size_t offset;
    unsigned flags;
};

void require(bool ok,const char* message) {
    if (!ok) {
        throw std::invalid_argument(message);
    }
}

Json load_json(
    const std::filesystem::path& path,
    std::size_t maximum
) {
    const auto size = std::filesystem::file_size(path);

    require(size > 0 && size <= maximum,
            "Tokenizer metadata size out of bounds");

    std::ifstream input(path,std::ios::binary);

    require(static_cast<bool>(input),
            "Cannot open tokenizer metadata");

    std::string bytes(static_cast<std::size_t>(size),'\0');

    input.read(
        bytes.data(),
        static_cast<std::streamsize>(bytes.size())
    );

    require(
        static_cast<std::size_t>(input.gcount()) ==
            bytes.size() &&
        input.peek() == std::char_traits<char>::eof(),
        "Tokenizer metadata changed or is truncated"
    );

    require(bytes.find('\0') == std::string::npos,
            "Raw NUL in tokenizer JSON");

    std::size_t events = 0;
    std::vector<std::set<std::string>> keys;

    auto callback = [&](
        int depth,
        Json::parse_event_t event,
        Json& value
    ) {
        require(depth <= 12 && ++events <= 1000000,
                "Tokenizer JSON complexity limit exceeded");

        if (event == Json::parse_event_t::object_start) {
            keys.emplace_back();
        } else if (event == Json::parse_event_t::object_end) {
            require(!keys.empty(),"Invalid JSON object stack");
            keys.pop_back();
        } else if (event == Json::parse_event_t::key) {
            const auto key = value.get<std::string>();

            require(
                !keys.empty() &&
                keys.back().insert(key).second,
                "Duplicate tokenizer JSON key"
            );
        }

        return true;
    };

    return Json::parse(bytes,callback,true,false);
}

const std::string_view chat_template =
    "{% for message in messages %}{% if loop.first and messages[0]['role'] != 'system' %}{{ '<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n' }}{% endif %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}";

std::uint64_t pair_key(Id a,Id b) {
    return (static_cast<std::uint64_t>(a) << 32U) |
        static_cast<std::uint64_t>(b);
}

constexpr Id missing_byte =
    std::numeric_limits<Id>::max();

constexpr std::size_t no_index =
    std::numeric_limits<std::size_t>::max();

} // namespace

struct ByteLevelTokenizer::Impl final {
    struct Merge final {
        std::size_t rank;
        Id result;
    };

    struct Special final {
        std::string text;
        Id id;
    };

    std::array<Id,256> byte_ids{};
    std::vector<std::string> tokens;
    std::vector<std::string> decoded;
    std::vector<bool> assigned;
    std::vector<bool> is_special;

    std::unordered_map<std::string,Id> vocabulary;
    std::unordered_map<std::uint64_t,Merge> merges;
    std::vector<Special> specials;

    Id bos = 0;
    Id eos = 0;

    Impl(
        const std::filesystem::path& tokenizer,
        const std::filesystem::path& config,
        std::size_t size
    ) {
        require(size >= 256 && size <= 65536,
                "Unsupported tokenizer vocabulary size");

        tokens.resize(size);
        decoded.resize(size);
        assigned.resize(size);
        is_special.resize(size);

        const auto root = load_json(
            tokenizer,8U*1024U*1024U
        );

        require(
            root.at("version") == "1.0" &&
            root.at("normalizer").is_null() &&
            root.at("post_processor").is_null() &&
            root.at("padding").is_null() &&
            root.at("truncation").is_null(),
            "Unsupported tokenizer metadata features"
        );

        const auto expected_pre = Json::parse(R"json(
        {"type":"Sequence","pretokenizers":[
        {"type":"Digits","individual_digits":true},
        {"type":"ByteLevel","add_prefix_space":false,
         "trim_offsets":true,"use_regex":true}]}
        )json");

        const auto expected_decoder = Json::parse(R"json(
        {"type":"ByteLevel","add_prefix_space":true,
         "trim_offsets":true,"use_regex":true}
        )json");

        require(
            root.at("pre_tokenizer") == expected_pre &&
            root.at("decoder") == expected_decoder,
            "Unsupported pre-tokenizer or decoder"
        );

        auto model = root.at("model");
        const auto vocab = model.at("vocab");
        const auto rules = model.at("merges");

        model.erase("vocab");
        model.erase("merges");

        const auto expected_model = Json::parse(R"json(
        {"type":"BPE","dropout":null,"unk_token":null,
         "continuing_subword_prefix":null,
         "end_of_word_suffix":null,"fuse_unk":false,
         "byte_fallback":false,"ignore_merges":false}
        )json");

        require(model == expected_model,
                "Unsupported BPE options");

        require(
            vocab.is_object() &&
            vocab.size() <= size &&
            rules.is_array() &&
            rules.size() <= 131072,
            "Invalid vocabulary or merge inventory"
        );

        auto add = [&](const std::string& token,
                       const Json& value) {
            require(
                value.is_number_unsigned() &&
                value.get<std::uint64_t>() < size &&
                !token.empty() &&
                token.size() <= 4096,
                "Invalid vocabulary entry"
            );

            validate_utf8(token);

            const auto id = value.get<Id>();

            if (assigned[id]) {
                require(tokens[id] == token,
                        "Duplicate vocabulary ID");
            } else {
                tokens[id] = token;
                assigned[id] = true;
            }

            const auto [it,inserted] =
                vocabulary.emplace(token,id);

            require(inserted || it->second == id,
                    "Duplicate vocabulary token");

            return id;
        };

        vocabulary.reserve(size);
        merges.reserve(rules.size());

        for (auto it = vocab.begin();
             it != vocab.end(); ++it) {

            add(it.key(),it.value());
        }

        const auto& added = root.at("added_tokens");

        require(added.is_array() && added.size() <= 256,
                "Invalid added-token inventory");

        for (const auto& entry : added) {
            require(
                entry.at("special") == true &&
                entry.at("single_word") == false &&
                entry.at("lstrip") == false &&
                entry.at("rstrip") == false &&
                entry.at("normalized").is_boolean(),
                "Unsupported added-token behavior"
            );

            const auto value =
                entry.at("content").get<std::string>();

            require(value.size() <= 256,
                    "Special token too long");

            const auto id = add(value,entry.at("id"));

            require(!is_special[id],
                    "Duplicate special token");

            is_special[id] = true;
            specials.push_back({value,id});
        }

        require(
            std::all_of(
                assigned.begin(),assigned.end(),
                [](bool value) { return value; }
            ),
            "Vocabulary IDs must be dense"
        );

        std::sort(
            specials.begin(),specials.end(),
            [](const Special& a,const Special& b) {
                if (a.text.size() != b.text.size()) {
                    return a.text.size() > b.text.size();
                }
                return a.id < b.id;
            }
        );

        std::unordered_map<std::uint32_t,unsigned>
            reverse_bytes;

        unsigned extra = 0;

        for (unsigned byte = 0; byte < 256; ++byte) {
            const bool direct =
                (byte >= 33U && byte <= 126U) ||
                (byte >= 161U && byte <= 172U) ||
                (byte >= 174U && byte <= 255U);

            const unsigned cp =
                direct ? byte : 256U + extra++;

            const auto name = small_utf8(cp);
            const auto it = vocabulary.find(name);

            // The mapping is complete, but some pretrained
            // BPE vocabularies omit individual byte symbols.
            require(
                it == vocabulary.end() ||
                !is_special[it->second],
                "Reserved token overlaps byte alphabet"
            );

            byte_ids[byte] = it == vocabulary.end()
                ? missing_byte : it->second;

            reverse_bytes.emplace(cp,byte);
        }

        for (std::size_t i = 0; i < size; ++i) {
            const auto& token = tokens[i];

            std::string bytes;
            bool mapped = true;

            for (std::size_t j = 0; j < token.size();) {
                const auto scalar = read_scalar(token,j);
                const auto it = reverse_bytes.find(scalar.cp);

                if (it == reverse_bytes.end()) {
                    mapped = false;
                    break;
                }

                bytes.push_back(
                    static_cast<char>(it->second)
                );

                j += scalar.size;
            }

            decoded[i] = mapped ? bytes : token;
        }

        for (std::size_t rank = 0;
             rank < rules.size(); ++rank) {

            require(rules[rank].is_string(),
                    "Unsupported merge representation");

            const auto rule =
                rules[rank].get<std::string>();

            const auto separator = rule.find(' ');

            require(
                separator != std::string::npos &&
                separator > 0 &&
                separator + 1 < rule.size() &&
                rule.find(' ',separator+1) ==
                    std::string::npos,
                "Invalid BPE merge rule"
            );

            const auto left = rule.substr(0,separator);
            const auto right = rule.substr(separator+1);

            const auto a = vocabulary.find(left);
            const auto b = vocabulary.find(right);
            const auto result = vocabulary.find(left+right);

            require(
                a != vocabulary.end() &&
                b != vocabulary.end() &&
                result != vocabulary.end(),
                "Merge references missing vocabulary entry"
            );

            require(
                merges.emplace(
                    pair_key(a->second,b->second),
                    Merge{rank,result->second}
                ).second,
                "Duplicate BPE merge pair"
            );
        }

        const auto cfg = load_json(config,65536);

        require(
            cfg.at("chat_template").get<std::string>()
                == chat_template,
            "Unsupported chat template"
        );

        const auto b = vocabulary.find("<|im_start|>");
        const auto e = vocabulary.find("<|im_end|>");

        require(
            b != vocabulary.end() &&
            e != vocabulary.end() &&
            is_special[b->second] &&
            is_special[e->second],
            "Required chat markers missing"
        );

        bos = b->second;
        eos = e->second;

        require(
            cfg.at("bos_token") == "<|im_start|>" &&
            cfg.at("eos_token") == "<|im_end|>",
            "Unexpected chat special-token configuration"
        );
    }

    void append(
        std::vector<Id>& output,
        Id id,
        std::size_t limit
    ) const {
        if (output.size() >= limit) {
            throw std::length_error("Token limit exceeded");
        }

        output.push_back(id);
    }

    void bpe(
        std::string_view bytes,
        std::vector<Id>& output,
        std::size_t limit
    ) const {
        if (bytes.empty()) return;

        struct Node final {
            Id id;
            std::size_t previous;
            std::size_t next;
            bool live;
        };

        struct Candidate final {
            std::size_t rank;
            std::size_t left;
            std::size_t right;
            Id left_id;
            Id right_id;
            Id result;
        };

        struct Later final {
            bool operator()(
                const Candidate& a,
                const Candidate& b
            ) const {
                if (a.rank != b.rank) {
                    return a.rank > b.rank;
                }

                return a.left > b.left;
            }
        };

        std::vector<Node> nodes;
        nodes.reserve(bytes.size());

        for (const auto byte : bytes) {
            const auto id =
                byte_ids[static_cast<unsigned char>(byte)];

            // The validated BPE profile has no unknown
            // token or byte fallback. Match the reference
            // by omitting missing symbols before merging.
            if (id == missing_byte) {
                continue;
            }

            const auto i = nodes.size();

            nodes.push_back({
                id,
                i == 0 ? no_index : i-1,
                no_index,
                true
            });

            if (i != 0) {
                nodes[i-1].next = i;
            }
        }

        if (nodes.empty()) return;

        std::priority_queue<
            Candidate,
            std::vector<Candidate>,
            Later
        > queue;

        auto enqueue = [&](std::size_t left) {
            if (left == no_index) return;

            const auto right = nodes[left].next;

            if (right == no_index) return;

            const auto found = merges.find(
                pair_key(nodes[left].id,nodes[right].id)
            );

            if (found != merges.end()) {
                queue.push({
                    found->second.rank,
                    left,right,
                    nodes[left].id,nodes[right].id,
                    found->second.result
                });
            }
        };

        for (std::size_t i = 0; i < nodes.size(); ++i) {
            enqueue(i);
        }

        while (!queue.empty()) {
            const auto item = queue.top();
            queue.pop();

            auto& left = nodes[item.left];
            auto& right = nodes[item.right];

            if (
                !left.live || !right.live ||
                left.next != item.right ||
                left.id != item.left_id ||
                right.id != item.right_id
            ) {
                continue;
            }

            left.id = item.result;
            left.next = right.next;
            right.live = false;

            if (left.next != no_index) {
                nodes[left.next].previous = item.left;
            }

            enqueue(left.previous);
            enqueue(item.left);
        }

        for (std::size_t i = 0;
             i != no_index; i = nodes[i].next) {

            require(
                !is_special[nodes[i].id],
                "Ordinary BPE emitted reserved token"
            );

            append(output,nodes[i].id,limit);
        }
    }

    void ordinary(
        std::string_view text,
        std::vector<Id>& output,
        std::size_t limit
    ) const {
        std::vector<Character> chars;
        chars.reserve(text.size());

        for (std::size_t i = 0; i < text.size();) {
            const auto s = read_scalar(text,i);

            require(s.valid,"Invalid UTF-8");

            chars.push_back({
                s.cp,i,unicode_flags(s.cp)
            });

            i += s.size;
        }

        auto offset = [&](std::size_t index) {
            return index == chars.size()
                ? text.size() : chars[index].offset;
        };

        auto emit = [&](std::size_t a,std::size_t b) {
            bpe(
                text.substr(
                    offset(a),
                    offset(b)-offset(a)
                ),
                output,limit
            );
        };

        // Digits(individual_digits=true) is applied
        // before the ByteLevel segmentation.

        std::size_t start = 0;

        while (start < chars.size()) {
            if ((chars[start].flags & 8U) != 0U) {
                emit(start,start+1);
                ++start;
                continue;
            }

            std::size_t end = start+1;

            while (
                end < chars.size() &&
                (chars[end].flags & 8U) == 0U
            ) {
                ++end;
            }

            std::size_t i = start;

            while (i < end) {

                std::size_t contraction = 0;

                if (chars[i].cp == 39U) {
                    constexpr std::array<
                        std::string_view,7
                    > endings{
                        "'s","'t","'re","'ve",
                        "'m","'ll","'d"
                    };

                    const auto tail = text.substr(
                        offset(i),offset(end)-offset(i)
                    );

                    for (const auto suffix : endings) {
                        if (tail.starts_with(suffix)) {
                            contraction = suffix.size();
                            break;
                        }
                    }
                }

                if (contraction != 0) {
                    emit(i,i+contraction);
                    i += contraction;
                    continue;
                }

                std::size_t j = i;

                if (
                    chars[i].cp == 32U &&
                    i+1 < end &&
                    category(chars[i+1].flags) != 4U
                ) {
                    ++j;
                }

                const unsigned group =
                    category(chars[j].flags);

                if (group != 4U) {
                    ++j;

                    while (
                        j < end &&
                        category(chars[j].flags) == group
                    ) {
                        ++j;
                    }
                } else {
                    ++j;

                    while (
                        j < end &&
                        category(chars[j].flags) == 4U
                    ) {
                        ++j;
                    }

                    // Whitespace before a non-space
                    // leaves the final space available
                    // for the next regex alternative.
                    if (j < end && j-i > 1) {
                        --j;
                    }
                }

                emit(i,j);
                i = j;
            }

            start = end;
        }
    }

    const Special* special_at(
        std::string_view text,
        std::size_t offset
    ) const {
        const auto tail = text.substr(offset);

        for (const auto& special : specials) {
            if (tail.starts_with(special.text)) {
                return &special;
            }
        }

        return nullptr;
    }
};

ByteLevelTokenizer::ByteLevelTokenizer(
    const std::filesystem::path& tokenizer,
    const std::filesystem::path& config,
    std::size_t vocabulary_size
)
    : impl_(std::make_unique<Impl>(
        tokenizer,config,vocabulary_size
    )) {}

ByteLevelTokenizer::~ByteLevelTokenizer() = default;

std::size_t
ByteLevelTokenizer::vocabulary_size() const noexcept {
    return impl_->tokens.size();
}

Id ByteLevelTokenizer::bos_token_id() const noexcept {
    return impl_->bos;
}

Id ByteLevelTokenizer::eos_token_id() const noexcept {
    return impl_->eos;
}

std::vector<Id> ByteLevelTokenizer::encode(
    std::string_view text,
    SpecialTokenPolicy policy,
    std::size_t token_limit
) const {
    if (
        text.size() > max_input_bytes ||
        token_limit == 0 ||
        token_limit > max_token_count
    ) {
        throw std::length_error("Tokenizer input limit");
    }

    validate_utf8(text);

    std::vector<Id> output;

    if (policy == SpecialTokenPolicy::literal) {
        impl_->ordinary(text,output,token_limit);
        return output;
    }

    require(
        policy == SpecialTokenPolicy::recognize ||
        policy == SpecialTokenPolicy::reject,
        "Invalid special-token policy"
    );

    std::size_t start = 0;

    for (std::size_t i = 0; i < text.size();) {

        const auto* special = impl_->special_at(text,i);

        if (special == nullptr) {
            i += read_scalar(text,i).size;
            continue;
        }

        require(
            policy == SpecialTokenPolicy::recognize,
            "Reserved special token in untrusted input"
        );

        impl_->ordinary(
            text.substr(start,i-start),
            output,token_limit
        );

        impl_->append(output,special->id,token_limit);

        i += special->text.size();
        start = i;
    }

    impl_->ordinary(
        text.substr(start),output,token_limit
    );

    return output;
}

std::string ByteLevelTokenizer::decode(
    std::span<const Id> ids,
    bool skip_special
) const {
    if (ids.size() > max_token_count) {
        throw std::length_error("Too many tokens to decode");
    }

    std::string bytes;

    for (const auto id : ids) {
        require(
            id < impl_->decoded.size(),
            "Token ID outside vocabulary"
        );

        if (skip_special && impl_->is_special[id]) {
            continue;
        }

        const auto& piece = impl_->decoded[id];

        if (piece.size() > max_decoded_bytes-bytes.size()) {
            throw std::length_error("Decoded text too large");
        }

        bytes += piece;
    }

    return utf8_lossy(bytes);
}

std::string ByteLevelTokenizer::format_chat(
    std::span<const ChatMessage> messages,
    bool generation_prompt
) const {
    require(
        !messages.empty() && messages.size() <= 64,
        "Invalid chat message count"
    );

    std::string result;

    auto append = [&](std::string_view value) {
        if (value.size() > max_input_bytes-result.size()) {
            throw std::length_error("Chat input too large");
        }

        result.append(value);
    };

    auto message = [&](std::string_view role,
                       std::string_view content) {
        validate_utf8(content);

        for (const auto& special : impl_->specials) {
            require(
                content.find(special.text) ==
                    std::string_view::npos,
                "Reserved marker in chat content"
            );
        }

        append("<|im_start|>");
        append(role);
        append("\n");
        append(content);
        append("<|im_end|>\n");
    };

    std::size_t index = 0;

    if (messages.front().role == "system") {
        message("system",messages.front().content);
        index = 1;
    } else {
        message(
            "system",
            "You are a helpful AI assistant named SmolLM, trained by Hugging Face"
        );
    }

    bool expect_user = true;

    for (; index < messages.size(); ++index) {
        const auto& item = messages[index];

        require(
            item.role ==
                (expect_user ? "user" : "assistant"),
            "Unsupported chat role sequence"
        );

        message(item.role,item.content);
        expect_user = !expect_user;
    }

    if (generation_prompt) {
        require(!expect_user,
                "Generation requires a final user message");

        append("<|im_start|>assistant\n");
    }

    return result;
}

std::vector<Id> ByteLevelTokenizer::encode_chat(
    std::span<const ChatMessage> messages,
    std::size_t token_limit
) const {
    return encode(
        format_chat(messages,true),
        SpecialTokenPolicy::recognize,
        token_limit
    );
}

} // namespace brainkoala::core
