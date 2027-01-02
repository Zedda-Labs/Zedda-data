"use client";

import { useEffect, useState, useCallback } from "react";
import * as api from "@/lib/api";
import type { AlertChannelRecord } from "@/lib/types";
import { Bell, Plus, Trash2, Send, Loader2, CheckCircle2, AlertTriangle } from "lucide-react";
import { toast } from "sonner";

interface AlertChannelsCardProps {
  projectId?: string;
}

/**
 * Configures Slack, Discord, and generic HTTP webhook alert channels for
 * PSI drift spikes, auto-retrain failures, and LLM monthly budget caps.
 */
export function AlertChannelsCard({ projectId }: AlertChannelsCardProps) {
  const [channels, setChannels] = useState<AlertChannelRecord[]>([]);
  const [name, setName] = useState("MLOps Slack Alerts");
  const [channelType, setChannelType] = useState<"slack" | "discord" | "webhook">("slack");
  const [webhookUrl, setWebhookUrl] = useState("");
  const [events, setEvents] = useState<string[]>(["drift", "budget_cap", "retrain_failed"]);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  const loadChannels = useCallback(() => {
    api.listAlertChannels(projectId).then(setChannels).catch(() => {});
  }, [projectId]);

  useEffect(() => {
    let active = true;
    api.listAlertChannels(projectId)
      .then(list => { if (active) setChannels(list); })
      .catch(() => {});
    return () => { active = false; };
  }, [projectId]);

  const toggleEvent = (ev: string) => {
    setEvents(prev => (prev.includes(ev) ? prev.filter(x => x !== ev) : [...prev, ev]));
  };

  const handleCreate = async () => {
    if (!webhookUrl.trim()) {
      toast.error("Enter a valid https:// Slack, Discord, or Webhook URL");
      return;
    }
    setSaving(true);
    try {
      await api.createAlertChannel({
        name: name.trim() || "Alert Channel",
        channel_type: channelType,
        webhook_url: webhookUrl.trim(),
        project_id: projectId,
        events: events.length > 0 ? events : ["drift", "budget_cap"],
      });
      setWebhookUrl("");
      toast.success("Alert channel saved (webhook URL encrypted at rest)");
      loadChannels();
    } catch (e: any) {
      toast.error(`Failed to add channel: ${e?.message || e}`);
    } finally {
      setSaving(false);
    }
  };

  const handleTest = async (id: string) => {
    setBusyId(id);
    try {
      const res = await api.testAlertChannel(id);
      if (res.sent) toast.success(`Test alert delivered (${res.status_code ?? 200})`);
      else toast.error(`Delivery failed: ${res.error || "Unknown error"}`);
      loadChannels();
    } catch (e: any) {
      toast.error(e?.message || "Test failed");
    } finally {
      setBusyId(null);
    }
  };

  const handleDelete = async (id: string) => {
    setBusyId(id);
    try {
      await api.deleteAlertChannel(id);
      toast.success("Alert channel removed");
      loadChannels();
    } catch (e: any) {
      toast.error(e?.message || "Delete failed");
    } finally {
      setBusyId(null);
    }
  };

  return (
    <div className="bi-card p-4 space-y-3">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <Bell className="w-4 h-4 text-primary" />
          <div>
            <h3 className="text-xs font-semibold text-foreground">Outbound Alert Webhooks (Slack / Discord)</h3>
            <p className="text-[11px] text-muted-foreground">
              Automatically notify your team when PSI drift exceeds threshold, retraining fails, or LLM budget crosses threshold.
            </p>
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-4 gap-2 items-end">
        <div>
          <label className="text-[10px] text-muted-foreground uppercase">Channel Name</label>
          <input
            type="text"
            value={name}
            onChange={e => setName(e.target.value)}
            className="w-full text-xs px-2 py-1.5 border border-border rounded mt-0.5 bg-white"
          />
        </div>
        <div>
          <label className="text-[10px] text-muted-foreground uppercase">Type</label>
          <select
            value={channelType}
            onChange={e => setChannelType(e.target.value as any)}
            className="w-full text-xs px-2 py-1.5 border border-border rounded mt-0.5 bg-white"
          >
            <option value="slack">Slack Webhook</option>
            <option value="discord">Discord Webhook</option>
            <option value="webhook">Generic HTTP JSON</option>
          </select>
        </div>
        <div className="md:col-span-2 flex gap-2">
          <div className="flex-1">
            <label className="text-[10px] text-muted-foreground uppercase">Webhook URL</label>
            <input
              type="password"
              value={webhookUrl}
              onChange={e => setWebhookUrl(e.target.value)}
              placeholder="https://hooks.slack.com/services/..."
              className="w-full text-xs px-2 py-1.5 border border-border rounded mt-0.5 bg-white font-mono"
            />
          </div>
          <button
            onClick={handleCreate}
            disabled={saving}
            className="self-end text-xs px-3 py-1.5 bg-primary text-primary-foreground rounded hover:bg-primary/90 flex items-center gap-1 disabled:opacity-50 h-[30px]"
          >
            {saving ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Plus className="w-3.5 h-3.5" />}
            Add
          </button>
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-3 text-[11px] text-muted-foreground">
        <span className="text-[10px] uppercase text-muted-foreground">Events:</span>
        {[
          { id: "drift", label: "Drift Breach" },
          { id: "budget_cap", label: "LLM Budget Alert" },
          { id: "retrain_failed", label: "Retrain Failure" },
        ].map(ev => (
          <label key={ev.id} className="flex items-center gap-1 cursor-pointer">
            <input
              type="checkbox"
              checked={events.includes(ev.id)}
              onChange={() => toggleEvent(ev.id)}
            />
            {ev.label}
          </label>
        ))}
      </div>

      {channels.length > 0 && (
        <div className="divide-y divide-border border border-border rounded">
          {channels.map(ch => (
            <div key={ch.id} className="px-3 py-2 text-xs flex flex-wrap items-center gap-2">
              <span className="px-1.5 py-0.5 rounded bg-muted font-mono text-[10px] uppercase text-foreground">
                {ch.channelType}
              </span>
              <span className="font-medium text-foreground">{ch.name}</span>
              <span className="font-mono text-[10px] text-muted-foreground truncate max-w-[200px]">
                {ch.webhookPreview}
              </span>
              <div className="flex gap-1">
                {(ch.events || []).map(ev => (
                  <span key={ev} className="text-[10px] px-1.5 py-0.5 rounded bg-accent text-primary font-mono">
                    {ev}
                  </span>
                ))}
              </div>
              <div className="ml-auto flex items-center gap-1.5">
                {ch.lastError ? (
                  <span className="text-[10px] text-red-600 flex items-center gap-0.5" title={ch.lastError}>
                    <AlertTriangle className="w-3 h-3" /> err
                  </span>
                ) : ch.lastTriggeredAt ? (
                  <span className="text-[10px] text-emerald-600 flex items-center gap-0.5">
                    <CheckCircle2 className="w-3 h-3" /> ok
                  </span>
                ) : null}
                <button
                  onClick={() => handleTest(ch.id)}
                  disabled={busyId === ch.id}
                  className="text-[11px] px-2 py-0.5 border border-border rounded hover:bg-muted flex items-center gap-1"
                >
                  {busyId === ch.id ? <Loader2 className="w-3 h-3 animate-spin" /> : <Send className="w-3 h-3" />}
                  Test
                </button>
                <button
                  onClick={() => handleDelete(ch.id)}
                  disabled={busyId === ch.id}
                  className="text-muted-foreground hover:text-red-600 p-1"
                  aria-label="Delete alert channel"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
