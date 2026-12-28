import { useState } from "react";
import { AgentChat, type ChatEntry } from "./components/AgentChat";
import { Dashboard } from "./components/Dashboard";
import { DraftsView } from "./components/DraftsView";

type View = "dashboard" | "agent" | "drafts";

const VIEWS: { id: View; label: string }[] = [
  { id: "dashboard", label: "Dashboard" },
  { id: "agent", label: "Agent" },
  { id: "drafts", label: "Drafts" },
];

export function App() {
  const [view, setView] = useState<View>("dashboard");
  // Kept here, not in the views, so that it survives switching between views.
  const [customerId, setCustomerId] = useState<number | null>(null);
  const [chat, setChat] = useState<ChatEntry[]>([]);

  return (
    <>
      <header className="topbar">
        <h1>ChurnGuard</h1>
        <nav aria-label="Main">
          {VIEWS.map(({ id, label }) => (
            <button key={id} aria-current={view === id ? "page" : undefined} onClick={() => setView(id)}>
              {label}
            </button>
          ))}
        </nav>
      </header>
      <main>
        {view === "dashboard" && (
          <Dashboard customerId={customerId} onSelect={setCustomerId} onAskAgent={() => setView("agent")} />
        )}
        {view === "agent" && (
          <AgentChat
            customerId={customerId}
            onSelectCustomer={setCustomerId}
            entries={chat}
            setEntries={setChat}
            onOpenDrafts={() => setView("drafts")}
          />
        )}
        {view === "drafts" && <DraftsView />}
      </main>
    </>
  );
}
