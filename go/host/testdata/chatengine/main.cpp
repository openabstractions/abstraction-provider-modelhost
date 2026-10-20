// A chat engine on OA's engine SDK for modelhost's chat@3 mapping test: it
// answers with the byte count of the conversation's last text, splitting a
// two-byte character across two flushes, with reasoning and one tool call.
#define OA_MODEL_BYTES_IMPLEMENTATION
#include <abstraction/provider/engine/base/rec.h>
#include <abstraction/inference/engine/rec.h>

#include <chrono>
#include <iterator>
#include <thread>
#ifdef _WIN32
#include <psapi.h>
#else
#include <csignal>
#include <sys/resource.h>
#endif
#include <optional>
#include <string>

namespace base = abstraction::provider::engine::base;
namespace chat = abstraction::inference::engine;
namespace oa = abstraction::engine;

struct Engine : base::Base, chat::ChatEngine {
    base::Loaded load(const base::Load&, const oa::Model&, const oa::Cancellation&) override { return {}; }
    void unload(const std::string&, const oa::Cancellation&) override {}
    base::AdapterLoaded load_adapter(const base::LoadAdapter&, const oa::Model&, const oa::Cancellation&) override { return {}; }
    void unload_adapter(const std::string&, const std::string&, const oa::Cancellation&) override {}
    base::MemoryUse memory(const oa::Cancellation&) override { return {}; }

    chat::Generated generate(const chat::Generate& request, oa::Records<chat::Message>& messages, std::istream& texts, const std::vector<oa::View>&,
                             std::ostream& text, std::ostream& reasoning, std::ostream& arguments, oa::Records<chat::ToolCall>& calls,
                             oa::RecordWriter<chat::ToolCall>& tool_calls, const std::function<void(const chat::TokenIds&)>& emit,
                             const oa::Cancellation& cancellation) override {
        bool streamed = false;
        for (const auto& tool : request.tools) {
            streamed = streamed || tool.name == "stream";
            if (tool.name == "slow") return slow(request, messages, texts, text);
            if (tool.name == "stuck") stop_reading();
            // compute holds the handler for a second before it reads, while
            // the SDK's reader keeps taking the launcher's frames.
            if (tool.name == "compute") std::this_thread::sleep_for(std::chrono::seconds(1));
        }
        if (streamed) return stream(request, messages, texts, text, reasoning, arguments, calls, tool_calls, cancellation);
        for (const auto& tool : request.tools) texts.ignore(tool.description_bytes + tool.parameters_bytes);
        chat::Message m;
        std::string last;
        while (messages.next(m)) {
            last.assign(static_cast<std::size_t>(m.text_bytes), '\0');
            texts.read(&last[0], m.text_bytes);
            texts.ignore(m.reasoning_bytes);
        }
        reasoning << "thinking" << std::flush;
        text << "caf\xC3" << std::flush;
        emit(chat::TokenIds{{1, 2}});
        text << "\xA9 " << last.size() << std::flush;
        chat::Generated g;
        g.finish = chat::Finish::ToolCalls;
        g.usage.prompt_tokens = 7;
        g.usage.completion_tokens = 3;
        g.tool_calls.push_back(chat::ToolCall{"c1", "look", "{}", std::nullopt});
        return g;
    }

    // slow reads texts one 64 KiB step at a time, pausing every 16 steps
    // as an engine busy with its prompt does, and answers the bytes it read
    // and its own peak memory in MiB at its start and at its end.
    chat::Generated slow(const chat::Generate& request, oa::Records<chat::Message>& messages, std::istream& texts, std::ostream& text) {
        const auto base = peak_mib();
        for (const auto& tool : request.tools) texts.ignore(tool.description_bytes + tool.parameters_bytes);
        chat::Message m;
        while (messages.next(m)) {
        }
        std::string step(65536, '\0');
        std::uint64_t length = 0;
        for (int i = 1;; ++i) {
            texts.read(&step[0], static_cast<std::streamsize>(step.size()));
            const auto got = static_cast<std::uint64_t>(texts.gcount());
            if (got == 0) break;
            length += got;
            if (i % 16 == 0) std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        text << length << " " << base << " " << peak_mib() << std::flush;
        chat::Generated g;
        g.finish = chat::Finish::Stop;
        return g;
    }

    // stop_reading suspends this whole process, its channel reader with it:
    // an engine that no longer takes bytes of its input.
    static void stop_reading() {
#ifdef _WIN32
        using Suspend = LONG(NTAPI*)(HANDLE);
        auto suspend = reinterpret_cast<Suspend>(GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "NtSuspendProcess"));
        if (suspend) suspend(GetCurrentProcess());
#else
        std::raise(SIGSTOP);
#endif
    }

    static std::uint64_t peak_mib() {
#ifdef _WIN32
        PROCESS_MEMORY_COUNTERS c{};
        c.cb = sizeof(c);
        K32GetProcessMemoryInfo(GetCurrentProcess(), &c, sizeof(c));
        return static_cast<std::uint64_t>(c.PeakWorkingSetSize) >> 20;
#else
        struct rusage u {};
        getrusage(RUSAGE_SELF, &u);
#ifdef __APPLE__
        return static_cast<std::uint64_t>(u.ru_maxrss) >> 20;
#else
        return static_cast<std::uint64_t>(u.ru_maxrss) >> 10;
#endif
#endif
    }

    // stream reads the whole conversation in 64 KiB pieces and answers its
    // message count, history call count and the FNV-1a hash and length of
    // every texts byte, with reasoning "first" at its first texts byte and
    // its peak memory in MiB at the end; it then writes 17 calls on tool_calls, the last with
    // 100 KiB of arguments on the arguments stream. A cancelled call stops
    // reading at once.
    chat::Generated stream(const chat::Generate&, oa::Records<chat::Message>& messages, std::istream& texts, std::ostream& text,
                           std::ostream& reasoning, std::ostream& arguments, oa::Records<chat::ToolCall>& calls, oa::RecordWriter<chat::ToolCall>& tool_calls,
                           const oa::Cancellation& cancellation) {
        std::uint64_t count = 0, history = 0, length = 0, hash = 1469598103934665603ull;
        chat::Message m;
        while (messages.next(m)) ++count;
        chat::ToolCall c;
        while (calls.next(c)) ++history;
        std::string step(65536, '\0');
        while (!cancellation.cancelled()) {
            texts.read(&step[0], static_cast<std::streamsize>(step.size()));
            const auto got = static_cast<std::size_t>(texts.gcount());
            if (got == 0) break;
            if (length == 0) reasoning << "first" << std::flush;
            for (std::size_t i = 0; i < got; ++i) hash = (hash ^ static_cast<unsigned char>(step[i])) * 1099511628211ull;
            length += got;
        }
        if (cancellation.cancelled()) throw std::runtime_error("cancelled");
        text << count << " " << history << " " << length << " " << hash << std::flush;
        reasoning << " peak=" << peak_mib() << std::flush;
        for (int i = 1; i <= 16; ++i) tool_calls.write(chat::ToolCall{"s" + std::to_string(i), "look", "{}", std::nullopt});
        const std::string big = "{\"x\":\"" + std::string(100 * 1024 - 8, 'y') + "\"}";
        tool_calls.write(chat::ToolCall{"s17", "look", "", static_cast<std::int32_t>(big.size())});
        arguments << big << std::flush;
        chat::Generated g;
        g.finish = chat::Finish::ToolCalls;
        return g;
    }
    void save_cache(const chat::CacheKey&, std::ostream&, const oa::Cancellation&) override {}
    void restore_cache(const chat::CacheKey&, oa::View, const oa::Cancellation&) override {}
};

int main() {
    Engine engine;
    return base::serve(engine);
}
