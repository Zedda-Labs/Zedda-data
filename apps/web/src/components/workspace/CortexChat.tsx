"use client";

import { useState, useRef, useEffect } from "react";
import { useAutoSage } from "@/lib/store";
import { Send, X, Sparkles, Loader2 } from "lucide-react";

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
    "Mere dataset ka summary do",
    "Best model kaun sa hai aur kyu?",
    "Accuracy kyu itni low hai?",
    "Top features kaun se hain?",
    "Next step kya karna chahiye?",
    "Drift detect hua hai kya?",
  ];

  return (
    <div className="fixed bottom-4 right-4 w-96 h-[500px] bg-white border border-stone-300 rounded-lg shadow-xl flex flex-col z-50">
      {/* Header */}
      <div className="h-10 border-b border-stone-200 flex items-center px-3 justify-between shrink-0">
        <div className="flex items-center gap-1.5">
          <Sparkles className="w-3.5 h-3.5 text-stone-700" />
          <span className="text-xs font-medium">Cortex Chat</span>
          <span className="text-[9px] px-1 py-0.5 bg-emerald-100 text-emerald-700 rounded">AI</span>
        </div>
        <button onClick={onClose} className="text-stone-400 hover:text-stone-600">
          <X className="w-3.5 h-3.5" />
        </button>
      </div>

      {/* Messages */}
      <div ref={scrollRef} className="flex-1 overflow-y-auto p-3 space-y-3">
        {messages.length === 0 && !thinking && (
          <div className="space-y-3">
            <div className="text-center py-4">
              <Sparkles className="w-6 h-6 mx-auto text-stone-300 mb-2" />
              <p className="text-xs text-stone-500">Cortex se kuch bhi poochho — Hindi, English, ya Hinglish mein.</p>
              <p className="text-[10px] text-stone-400 mt-1">Real AI answers based on your actual project data.</p>
            </div>
            <div className="space-y-1">
              <p className="text-[10px] text-stone-500 uppercase tracking-wider">Try asking:</p>
              {suggestedQuestions.map(q => (
                <button
                  key={q}
                  onClick={() => { setInput(q); }}
                  className="block w-full text-left text-xs px-2 py-1.5 border border-stone-200 rounded hover:bg-stone-50"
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
                ? "bg-stone-900 text-white"
                : "bg-stone-100 text-stone-800"
            }`}>
              {m.content}
            </div>
          </div>
        ))}

        {thinking && (
          <div className="flex justify-start">
            <div className="bg-stone-100 px-3 py-2 rounded-lg text-xs text-stone-500 flex items-center gap-1">
              <Loader2 className="w-3 h-3 animate-spin" /> soch raha hoon…
            </div>
          </div>
        )}
      </div>

      {/* Input */}
      <div className="border-t border-stone-200 p-2 shrink-0">
        <div className="flex gap-1">
          <input
            type="text"
            value={input}
            onChange={e => setInput(e.target.value)}
            onKeyDown={e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); handleSend(); } }}
            placeholder="Kuch bhi poochho… (Hindi/English)"
            className="flex-1 text-xs px-2 py-1.5 border border-stone-300 rounded focus:outline-none focus:ring-1 focus:ring-stone-900"
          />
          <button
            onClick={handleSend}
            disabled={!input.trim() || thinking}
            className="px-2 py-1.5 bg-stone-900 text-white rounded hover:bg-stone-800 disabled:opacity-30"
          >
            <Send className="w-3 h-3" />
          </button>
        </div>
      </div>
    </div>
  );
}
