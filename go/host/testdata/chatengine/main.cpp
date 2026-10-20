// A chat engine on OA's engine SDK for modelhost's chat@3 mapping test: it
// answers with the byte count of the conversation's last text, splitting a
// two-byte character across two flushes, with reasoning and one tool call.
#define OA_MODEL_BYTES_IMPLEMENTATION
#include <abstraction/provider/engine/base/rec.h>
#include <abstraction/inference/engine/rec.h>

#include <iterator>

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
                             std::ostream& text, std::ostream& reasoning, const std::function<void(const chat::TokenIds&)>& emit,
                             const oa::Cancellation&) override {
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
        g.tool_calls.push_back(chat::ToolCall{"c1", "look", "{}"});
        return g;
    }
    void save_cache(const chat::CacheKey&, std::ostream&, const oa::Cancellation&) override {}
    void restore_cache(const chat::CacheKey&, oa::View, const oa::Cancellation&) override {}
};

int main() {
    Engine engine;
    return base::serve(engine);
}
