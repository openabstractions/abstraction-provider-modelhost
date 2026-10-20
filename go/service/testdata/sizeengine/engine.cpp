// A stand-in chat engine for request sizes. It serves abstraction.inference/chat@3
// on the endpoint its launcher passes as --endpoint oa-endpoint:<N>, through
// the generated dispatcher and abstraction/ipc/receiver.hpp. It answers with
// the text of every message part it read, so the caller can compare what
// arrived byte for byte, and reads no model. --max-request N states the
// receiver's request size; 0 states none, as an older engine does.
#include <abstraction/ipc/receiver.hpp>
#include <abstraction/inference/api/rec.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace api = abstraction::inference::api;

namespace {
constexpr const char* kProgram = "size-engine";
constexpr std::int64_t kRetentionMs = 60000;
constexpr std::size_t kChunk = 32 << 10;

class ChatEngine : public api::ChatV3 {
public:
    api::ChatHistoryRead get_history_window() override {
        api::ChatHistoryRead read;
        read.outcome = api::ChatHistoryOutcome::Available;
        abstraction::job::acceptance::HistoryWindow window;
        window.logical_owner = kProgram;
        window.history_epoch = "size-engine-epoch";
        window.minimum_retention_ms = kRetentionMs;
        window.result_retention_ms = kRetentionMs;
        read.window = window;
        return read;
    }
    api::ChatAdmission start(const api::RequestV3& request) override {
        std::string received;
        for (const auto& message : request.content.messages)
            for (const auto& part : message.parts)
                if (part.kind == api::PartKind::Text) received += part.text;
        std::vector<api::ChatEvent> events;
        for (std::size_t at = 0; at < received.size();) {
            std::size_t end = std::min(received.size(), at + kChunk);
            // Never split a UTF-8 sequence between two answers.
            while (end < received.size() && end > at + 1 && (static_cast<unsigned char>(received[end]) & 0xC0) == 0x80) --end;
            api::ChatEvent event;
            event.kind = api::ChatEventKind::Part;
            api::ChatPart part;
            part.kind = api::ChatPartKind::Text;
            part.text = received.substr(at, end - at);
            event.part = part;
            events.push_back(std::move(event));
            at = end;
        }
        api::ChatEvent end_event;
        end_event.kind = api::ChatEventKind::End;
        api::ChatResult result;
        result.outcome = api::ChatResultOutcome::Completed;
        result.finish_reason = "stop";
        end_event.end = result;
        events.push_back(std::move(end_event));
        for (std::size_t i = 0; i < events.size(); ++i) events[i].sequence = static_cast<std::int64_t>(i);

        std::lock_guard<std::mutex> lock(mu_);
        api::ChatAdmission admission;
        admission.outcome = api::ChatStartOutcome::Accepted;
        admission.request = "chat-" + std::to_string(requests_.size() + 1);
        admission.server = kProgram;
        admission.model = kProgram;
        admission.retention_ms = kRetentionMs;
        admission.idle_ms = kRetentionMs;
        admission.retained_deltas = 1024;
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
    std::string endpoint;
    std::uint32_t max_request = 0;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (std::strcmp(argv[i], "--endpoint") == 0) endpoint = argv[i + 1];
        else if (std::strcmp(argv[i], "--max-request") == 0) max_request = static_cast<std::uint32_t>(std::strtoul(argv[i + 1], nullptr, 10));
        else return 2;
    }
    if (endpoint.empty()) return 2;
    try {
        abstraction::ipc::ReceiverOptions options;
        options.log = [](const std::string& line) { std::fprintf(stderr, "%s\n", line.c_str()); };
        options.capabilities = abstraction::ipc::kCapabilityTimeout;
        options.max_request = max_request;
        abstraction::ipc::Receiver receiver(endpoint, options);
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
