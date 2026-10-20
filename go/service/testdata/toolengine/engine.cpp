// A stand-in chat engine for tool calls. It serves abstraction.inference/chat@3
// on the endpoint its launcher passes as --endpoint oa-endpoint:<N>, through
// the generated dispatcher and abstraction/ipc/receiver.hpp. It answers a
// request with its last tool call under another name, so the answer is as
// large as the request's, and reads no model.
#include <abstraction/ipc/receiver.hpp>
#include <abstraction/inference/api/rec.h>

#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace api = abstraction::inference::api;

namespace {
constexpr const char* kProgram = "tool-engine";
constexpr std::int64_t kRetentionMs = 60000;

class ChatEngine : public api::ChatV3 {
public:
    api::ChatHistoryRead get_history_window() override {
        api::ChatHistoryRead read;
        read.outcome = api::ChatHistoryOutcome::Available;
        abstraction::job::acceptance::HistoryWindow window;
        window.logical_owner = kProgram;
        window.history_epoch = "tool-engine-epoch";
        window.minimum_retention_ms = kRetentionMs;
        window.result_retention_ms = kRetentionMs;
        read.window = window;
        return read;
    }
    api::ChatAdmission start(const api::RequestV3& request) override {
        api::ChatPart call;
        call.kind = api::ChatPartKind::ToolCall;
        for (const auto& message : request.content.messages)
            for (const auto& part : message.parts)
                if (part.kind == api::PartKind::ToolCall) {
                    call.call_id = "answer";
                    call.name = "back-" + part.name;
                    call.arguments = part.arguments;
                }
        std::vector<api::ChatEvent> events(3);
        events[0].kind = api::ChatEventKind::Part;
        events[0].part = call;
        events[1].kind = api::ChatEventKind::BlockEnd;
        events[1].block_end = api::ChatBlockEnd{};
        events[2].kind = api::ChatEventKind::End;
        api::ChatResult result;
        result.outcome = api::ChatResultOutcome::Completed;
        result.finish_reason = "tool_calls";
        events[2].end = result;
        for (std::size_t i = 0; i < events.size(); ++i) events[i].sequence = static_cast<std::int64_t>(i);

        std::lock_guard<std::mutex> lock(mu_);
        api::ChatAdmission admission;
        admission.outcome = api::ChatStartOutcome::Accepted;
        admission.request = "chat-" + std::to_string(requests_.size() + 1);
        admission.server = kProgram;
        admission.model = kProgram;
        admission.retention_ms = kRetentionMs;
        admission.idle_ms = kRetentionMs;
        admission.retained_deltas = 256;
        requests_[admission.request] = std::move(events);
        return admission;
    }
    api::ChatPage observe(const std::string& request, const std::int64_t& cursor, const std::int64_t&,
                          const std::int64_t&, const std::int64_t&) override {
        std::lock_guard<std::mutex> lock(mu_);
        api::ChatPage page;
        const auto& events = requests_[request];
        page.outcome = api::PageOutcome::Page;
        if (cursor < static_cast<std::int64_t>(events.size())) page.events.push_back(events[static_cast<std::size_t>(cursor)]);
        page.next = cursor + static_cast<std::int64_t>(page.events.size());
        page.at_end = page.next >= static_cast<std::int64_t>(events.size());
        return page;
    }
    api::ChatCancellation cancel(const std::string&) override {
        api::ChatCancellation result;
        result.outcome = api::CancelOutcome::Unknown;
        return result;
    }

private:
    std::mutex mu_;
    std::map<std::string, std::vector<api::ChatEvent>> requests_;
};
}  // namespace

int main(int argc, char** argv) {
    if (argc != 3 || std::strcmp(argv[1], "--endpoint") != 0) return 2;
    try {
        abstraction::ipc::ReceiverOptions options;
        options.log = [](const std::string& line) { std::fprintf(stderr, "%s\n", line.c_str()); };
        options.capabilities = abstraction::ipc::kCapabilityTimeout;
        abstraction::ipc::Receiver receiver(argv[2], options);
        ChatEngine chat;
        api::ChatV3Dispatcher dispatcher(chat);
        abstraction::ipc::ReceiverHandlers handlers;
        handlers.watched = [&](std::string_view frame, const std::atomic<bool>& closed) -> std::string {
            const std::string service = api::detail::service_payload(frame).service;
            if (service == api::kEndpointContract || service == api::kEndpointV2Contract)
                return api::describe_endpoint(frame, kProgram, "0.1.0", dispatcher);
            return dispatcher.exchange_frame(frame, &closed);
        };
        receiver.serve(handlers);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s: %s\n", kProgram, e.what());
        return 3;
    }
    return 0;
}
