"use client";

import { useState, useRef, useEffect } from "react";
import { useAutoSage } from "@/lib/store";
import { Send, X, Bot, Loader2 } from "lucide-react";

export function CortexChat({ onClose }: { onClose: () => void }) {
  const { currentProjectId, chatMessages, askAssistant } = useAutoSage();
  const [input, setInput] = useState("");
  const [thinking, setThinking] = useState(false);
  const messages = currentProjectId ? (chatMessages[currentProjectId] || []) : [];
  const scrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [messages.length, thinking]);

  const handleSend = async () => {
    if (!input.trim() || thinking) return;
    const q = input;
    setInput("");
    setThinking(true);
    try {
      await askAssistant(q);
    } catch (e) {
      console.error(e);
    } finally {
      setThinking(false);
    }
  };

  const suggestedQuestions = [
    "Summarize my dataset",
    "Which model performed best and why?",
    "Why is model accuracy low?",
    "What are the top features?",
    "What should I do next?",
    "Has any data drift been detected?",
  ];

  return (
    <div className="fixed bottom-4 right-4 w-96 h-[500px] bg-card border border-border rounded-lg shadow-lg flex flex-col z-50">
      {/* Header */}
      <div className="h-10 border-b border-border flex items-center px-3 justify-between shrink-0">
        <div className="flex items-center gap-1.5">
          <Bot className="w-3.5 h-3.5 text-primary" />
          <span className="text-xs font-medium text-foreground">Cortex Assistant</span>
          <span className="text-[10px] px-1.5 py-0.5 bg-accent text-accent-foreground rounded font-medium">Beta</span>
        </div>
        <button onClick={onClose} aria-label="Close Cortex Assistant" className="text-muted-foreground hover:text-foreground">
          <X className="w-3.5 h-3.5" />
        </button>
      </div>

      {/* Messages */}
      <div ref={scrollRef} className="flex-1 overflow-y-auto p-3 space-y-3">
        {messages.length === 0 && !thinking && (
          <div className="space-y-3">
            <div className="text-center py-4">
              <Bot className="w-6 h-6 mx-auto text-muted-foreground mb-2" />
              <p className="text-xs text-muted-foreground">Ask questions about your active dataset, models, and drift reports.</p>
            </div>
            <div className="space-y-1">
              <p className="text-[10px] text-muted-foreground uppercase tracking-wider">Suggested prompts:</p>
              {suggestedQuestions.map(q => (
                <button
                  key={q}
                  onClick={() => { setInput(q); }}
                  className="block w-full text-left text-xs px-2.5 py-1.5 border border-border rounded hover:bg-muted text-foreground"
                >
                  {q}
                </button>
              ))}
            </div>
          </div>
        )}

        {messages.map(m => (
          <div key={m.id} className={`flex ${m.role === "user" ? "justify-end" : "justify-start"}`}>
            <div className={`max-w-[85%] px-3 py-2 rounded-lg text-xs whitespace-pre-wrap ${
              m.role === "user"
                ? "bg-primary text-primary-foreground"
                : "bg-muted text-foreground"
            }`}>
              {m.content}
            </div>
          </div>
        ))}

        {thinking && (
          <div className="flex justify-start">
            <div className="bg-muted px-3 py-2 rounded-lg text-xs text-muted-foreground flex items-center gap-1">
              <Loader2 className="w-3 h-3 animate-spin" /> Thinking…
            </div>
          </div>
        )}
      </div>

      {/* Input */}
      <div className="border-t border-border p-2 shrink-0">
        <div className="flex gap-1">
          <input
            type="text"
            aria-label="Ask Cortex"
            value={input}
            onChange={e => setInput(e.target.value)}
            onKeyDown={e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); handleSend(); } }}
            placeholder="Ask about your dataset, models, or drift…"
            className="flex-1 text-xs px-2.5 py-1.5 border border-border bg-background text-foreground rounded focus:outline-none focus:ring-1 focus:ring-primary"
          />
          <button
            onClick={handleSend}
            disabled={!input.trim() || thinking}
            aria-label="Send message"
            className="px-2.5 py-1.5 bg-primary text-primary-foreground rounded hover:bg-primary/90 disabled:opacity-30"
          >
            <Send className="w-3 h-3" />
          </button>
        </div>
      </div>
    </div>
  );
}
