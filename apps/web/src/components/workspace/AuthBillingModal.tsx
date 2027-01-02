"use client";

import { useEffect, useState } from "react";
import { useAutoSage } from "@/lib/store";
import * as api from "@/lib/api";
import { copyToClipboard } from "@/lib/utils";
import {
  X, ShieldCheck, Key, Building2, CreditCard, LogOut, Copy, RefreshCw, UserPlus, CheckCircle2, ArrowUpRight,
} from "lucide-react";
import { toast } from "sonner";
import { Dialog, DialogContent, DialogHeader, DialogTitle } from "@/components/ui/dialog";

type ModalTab = "account" | "orgs" | "billing";

export function AuthBillingModal({
  onClose,
  initialTab = "account",
}: {
  onClose: () => void;
  initialTab?: ModalTab;
}) {
  const {
    user,
    org,
    organizations,
    planTier,
    loginUser,
    registerUser,
    logoutUser,
    switchOrganization,
    rotatePersonalApiKey,
    hydrateAuth,
  } = useAutoSage();

  const [tab, setTab] = useState<ModalTab>(initialTab);
  const [authMode, setAuthMode] = useState<"login" | "register">("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [name, setName] = useState("");
  const [orgName, setOrgName] = useState("");
  const [busy, setBusy] = useState(false);

  const [inviteEmail, setInviteEmail] = useState("");
  const [inviteRole, setInviteRole] = useState<"admin" | "data_scientist" | "analyst" | "viewer">("data_scientist");
  const [generatedInviteToken, setGeneratedInviteToken] = useState<string | null>(null);
  const [acceptToken, setAcceptToken] = useState("");

  const [plans, setPlans] = useState<any[]>([]);
  const [usage, setUsage] = useState<any>(null);

  useEffect(() => {
    api.listBillingPlans().then(setPlans).catch(() => {});
    if (user) {
      api.getBillingUsage().then(setUsage).catch(() => {});
    }
  }, [user, planTier]);

  const handleAuthSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    try {
      if (authMode === "login") {
        await loginUser(email, password);
        toast.success("Signed in successfully");
      } else {
        await registerUser(email, password, name || undefined, orgName || undefined);
        toast.success("Organization & account created");
      }
      onClose();
    } catch (err: any) {
      toast.error(err?.message || "Authentication failed");
    } finally {
      setBusy(false);
    }
  };

  const handleRotateKey = async () => {
    setBusy(true);
    try {
      await rotatePersonalApiKey();
      toast.success("Personal API key rotated");
    } catch (err: any) {
      toast.error(err?.message || "Failed to rotate key");
    } finally {
      setBusy(false);
    }
  };

  const handleInvite = async () => {
    if (!inviteEmail.trim()) return;
    setBusy(true);
    try {
      const res = await api.inviteOrgMember({ email: inviteEmail.trim(), role: inviteRole });
      setGeneratedInviteToken(res?.invite_token || null);
      toast.success(`Invitation created for ${inviteEmail} as ${inviteRole} (share token manually; email delivery not configured)`);
      setInviteEmail("");
    } catch (err: any) {
      toast.error(err?.message || "Invite failed");
    } finally {
      setBusy(false);
    }
  };

  const handleAcceptInvite = async () => {
    if (!acceptToken.trim()) return;
    setBusy(true);
    try {
      await api.acceptOrgInvite({ token: acceptToken.trim() });
      await hydrateAuth();
      setAcceptToken("");
      toast.success("Organization invitation accepted");
    } catch (err: any) {
      toast.error(err?.message || "Failed to accept invitation");
    } finally {
      setBusy(false);
    }
  };

  const handleUpgrade = async (planId: "free" | "pro" | "enterprise") => {
    setBusy(true);
    try {
      try {
        const checkout = await api.createBillingCheckout(planId, "stripe");
        if (checkout?.checkout_url && typeof window !== "undefined") {
          toast.info("Redirecting to secure Stripe Checkout…");
          window.location.assign(checkout.checkout_url);
          return;
        }
      } catch (checkoutErr: any) {
        const msg = String(checkoutErr?.message || "");
        if (!msg.includes("501") && !msg.toLowerCase().includes("live billing api credentials")) {
          throw checkoutErr;
        }
      }
      await api.upgradeOrgPlan(planId);
      await hydrateAuth();
      const updated = await api.getBillingUsage().catch(() => null);
      if (updated) setUsage(updated);
      toast.success(`Switched organization to ${planId.toUpperCase()} plan`);
    } catch (err: any) {
      toast.error(err?.message || "Plan update failed");
    } finally {
      setBusy(false);
    }
  };

  return (
    <Dialog open onOpenChange={(open) => { if (!open) onClose(); }}>
      <DialogContent showCloseButton={false} className="sm:max-w-3xl p-0 max-h-[90vh] overflow-hidden flex flex-col gap-0">
        <DialogHeader className="px-5 py-3.5 border-b border-border flex-row items-center justify-between bg-muted">
          <div className="flex items-center gap-2">
            <ShieldCheck className="w-4 h-4 text-primary" />
            <DialogTitle className="text-sm font-semibold text-foreground">Account, Organizations & SaaS Billing</DialogTitle>
          </div>
          <button type="button" onClick={onClose} aria-label="Close account modal" className="text-muted-foreground hover:text-foreground">
            <X className="w-4 h-4" />
          </button>
        </DialogHeader>

        <div className="flex border-b border-border px-5 gap-2 bg-white">
          {[
            { id: "account", label: "Account & API Key", icon: Key },
            { id: "orgs", label: "Organizations & RBAC", icon: Building2 },
            { id: "billing", label: "Plan & Quotas", icon: CreditCard },
          ].map(t => {
            const Icon = t.icon;
            return (
              <button
                key={t.id}
                onClick={() => setTab(t.id as ModalTab)}
                className={`flex items-center gap-1.5 px-3 py-2.5 text-xs border-b-2 transition ${
                  tab === t.id
                    ? "border-primary/40 text-primary font-semibold"
                    : "border-transparent text-muted-foreground hover:text-foreground"
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                {t.label}
              </button>
            );
          })}
        </div>

        <div className="p-5 overflow-y-auto space-y-4">
          {tab === "account" && (
            !user ? (
              <form onSubmit={handleAuthSubmit} className="space-y-3 max-w-md mx-auto py-2">
                <div className="flex rounded-md border border-border p-0.5 text-xs bg-muted">
                  <button
                    type="button"
                    onClick={() => setAuthMode("login")}
                    className={`flex-1 py-1.5 rounded ${authMode === "login" ? "bg-white shadow-sm font-medium" : "text-muted-foreground"}`}
                  >
                    Sign In
                  </button>
                  <button
                    type="button"
                    onClick={() => setAuthMode("register")}
                    className={`flex-1 py-1.5 rounded ${authMode === "register" ? "bg-white shadow-sm font-medium" : "text-muted-foreground"}`}
                  >
                    Create Account & Org
                  </button>
                </div>

                {authMode === "register" && (
                  <div className="grid grid-cols-2 gap-2">
                    <div>
                      <label className="text-[11px] text-muted-foreground">Full Name</label>
                      <input
                        type="text"
                        value={name}
                        onChange={e => setName(e.target.value)}
                        placeholder="Jane Doe"
                        className="w-full text-xs px-2.5 py-1.5 border border-border rounded mt-0.5"
                      />
                    </div>
                    <div>
                      <label className="text-[11px] text-muted-foreground">Organization Name</label>
                      <input
                        type="text"
                        value={orgName}
                        onChange={e => setOrgName(e.target.value)}
                        placeholder="Acme ML Lab"
                        className="w-full text-xs px-2.5 py-1.5 border border-border rounded mt-0.5"
                      />
                    </div>
                  </div>
                )}

                <div>
                  <label className="text-[11px] text-muted-foreground">Email</label>
                  <input
                    type="email"
                    required
                    value={email}
                    onChange={e => setEmail(e.target.value)}
                    placeholder="you@company.com"
                    className="w-full text-xs px-2.5 py-1.5 border border-border rounded mt-0.5"
                  />
                </div>
                <div>
                  <label className="text-[11px] text-muted-foreground">Password (min 8 chars)</label>
                  <input
                    type="password"
                    required
                    minLength={8}
                    value={password}
                    onChange={e => setPassword(e.target.value)}
                    placeholder="••••••••"
                    className="w-full text-xs px-2.5 py-1.5 border border-border rounded mt-0.5"
                  />
                </div>
                <button
                  type="submit"
                  disabled={busy}
                  className="w-full text-xs py-2 bg-primary text-primary-foreground rounded hover:bg-primary/90 disabled:opacity-50 font-medium"
                >
                  {busy ? "Authenticating…" : authMode === "login" ? "Sign In with JWT" : "Register Organization"}
                </button>
              </form>
            ) : (
              <div className="space-y-4">
                <div className="border border-border rounded-lg p-4 flex items-center justify-between flex-wrap gap-3 bg-muted">
                  <div>
                    <p className="text-sm font-semibold text-foreground">{user.name}</p>
                    <p className="text-xs text-muted-foreground">{user.email}</p>
                    <div className="flex items-center gap-2 mt-1.5">
                      <span className="text-[10px] px-2 py-0.5 rounded bg-accent text-primary font-mono uppercase">
                        role: {user.role}
                      </span>
                      <span className="text-[10px] px-2 py-0.5 rounded bg-emerald-100 text-emerald-800 font-mono uppercase">
                        plan: {planTier}
                      </span>
                    </div>
                  </div>
                  <button
                    onClick={() => { logoutUser(); toast.success("Signed out"); }}
                    className="text-xs px-3 py-1.5 border border-border rounded hover:bg-white flex items-center gap-1.5 text-foreground"
                  >
                    <LogOut className="w-3.5 h-3.5" /> Sign Out
                  </button>
                </div>

                <div className="border border-border rounded-lg p-4 space-y-2">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold text-foreground">Personal API Key (`X-API-Key` / `Bearer`)</span>
                    <button
                      onClick={handleRotateKey}
                      disabled={busy}
                      className="text-[11px] px-2.5 py-1 border border-border rounded hover:bg-muted flex items-center gap-1"
                    >
                      <RefreshCw className="w-3 h-3" /> Rotate Key
                    </button>
                  </div>
                  <div className="flex items-center gap-2">
                    <code className="flex-1 text-[11px] font-mono bg-muted border border-border text-foreground px-3 py-1.5 rounded truncate">
                      {user.apiKey || "Hashed at rest (click Rotate Key to reveal a new secret once)"}
                    </code>
                    <button
                      type="button"
                      disabled={!user.apiKey}
                      onClick={() => { if (user.apiKey) void copyToClipboard(user.apiKey, "API key copied"); }}
                      className="text-[11px] px-2.5 py-1.5 border border-border rounded hover:bg-muted disabled:opacity-40 flex items-center gap-1"
                    >
                      <Copy className="w-3 h-3" /> Copy
                    </button>
                  </div>
                </div>
              </div>
            )
          )}

          {tab === "orgs" && (
            !user ? (
              <p className="text-xs text-muted-foreground text-center py-6">Sign in first to manage organizations and invite team members.</p>
            ) : (
              <div className="space-y-4">
                <div className="space-y-2">
                  <h4 className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">Your Organizations</h4>
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
                    {organizations.map(o => (
                      <div key={o.id} className={`border rounded-lg p-3 flex items-center justify-between ${o.id === org?.id ? "border-primary/40 bg-accent" : "border-border"}`}>
                        <div>
                          <p className="text-xs font-semibold text-foreground">{o.name}</p>
                          <p className="text-[11px] text-muted-foreground font-mono">role={o.role} · plan={o.planTier}</p>
                        </div>
                        {o.id === org?.id ? (
                          <span className="text-[10px] px-2 py-0.5 rounded bg-primary text-primary-foreground font-medium">Active</span>
                        ) : (
                          <button
                            onClick={() => switchOrganization(o.id)}
                            className="text-[11px] px-2.5 py-1 border border-border rounded hover:bg-white"
                          >
                            Switch
                          </button>
                        )}
                      </div>
                    ))}
                  </div>
                </div>

                {user.role === "admin" && (
                  <div className="border border-border rounded-lg p-4 space-y-2.5">
                    <h4 className="text-xs font-semibold flex items-center gap-1.5 text-foreground">
                      <UserPlus className="w-3.5 h-3.5 text-primary" /> Invite Member to {org?.name}
                    </h4>
                    <div className="flex flex-wrap gap-2">
                      <input
                        type="email"
                        value={inviteEmail}
                        onChange={e => setInviteEmail(e.target.value)}
                        placeholder="colleague@company.com"
                        className="flex-1 text-xs px-2.5 py-1.5 border border-border rounded"
                      />
                      <select
                        value={inviteRole}
                        onChange={e => setInviteRole(e.target.value as any)}
                        className="text-xs px-2.5 py-1.5 border border-border rounded bg-white"
                      >
                        <option value="data_scientist">data_scientist (Approve/Promote)</option>
                        <option value="analyst">analyst (BI & Experiments)</option>
                        <option value="viewer">viewer (Read-Only)</option>
                        <option value="admin">admin (Full Control)</option>
                      </select>
                      <button
                        onClick={handleInvite}
                        disabled={busy}
                        className="text-xs px-3 py-1.5 bg-primary text-primary-foreground rounded hover:bg-primary/90"
                      >
                        Invite
                      </button>
                    </div>
                    {generatedInviteToken && (
                      <div className="flex items-center gap-2 pt-1">
                        <code className="flex-1 text-[11px] font-mono bg-muted border border-border text-foreground px-2.5 py-1 rounded truncate">
                          {generatedInviteToken}
                        </code>
                        <button
                          type="button"
                          onClick={() => { void copyToClipboard(generatedInviteToken, "Invite token copied"); }}
                          className="text-[11px] px-2 py-1 border border-border rounded hover:bg-muted"
                        >
                          Copy Token
                        </button>
                      </div>
                    )}
                  </div>
                )}

                <div className="border border-border rounded-lg p-4 space-y-2">
                  <h4 className="text-xs font-semibold text-foreground">Accept Organization Invitation</h4>
                  <div className="flex gap-2">
                    <input
                      type="text"
                      value={acceptToken}
                      onChange={e => setAcceptToken(e.target.value)}
                      placeholder="inv_..."
                      className="flex-1 text-xs px-2.5 py-1.5 border border-border rounded font-mono"
                    />
                    <button
                      type="button"
                      onClick={handleAcceptInvite}
                      disabled={busy}
                      className="text-xs px-3 py-1.5 bg-primary text-primary-foreground rounded hover:bg-primary/90"
                    >
                      Accept
                    </button>
                  </div>
                </div>
              </div>
            )
          )}

          {tab === "billing" && (
            <div className="space-y-4">
              {usage && (
                <div className="border border-border rounded-lg p-4 space-y-3 bg-muted">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold text-foreground">Monthly Usage ({usage.period}) — {usage.plan?.name}</span>
                    <span className="text-[11px] font-mono text-primary">{usage.plan?.id?.toUpperCase()}</span>
                  </div>
                  <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                    {[
                      { label: "Training Runs", cur: usage.usage?.training_runs ?? 0, max: usage.plan?.limits?.max_monthly_training_runs ?? 10 },
                      { label: "Active Endpoints", cur: usage.usage?.active_deployments ?? 0, max: usage.plan?.limits?.max_concurrent_deployments ?? 2 },
                      { label: "Predictions", cur: usage.usage?.predictions ?? 0, max: usage.plan?.limits?.max_monthly_predictions ?? 5000 },
                      { label: "BI Queries", cur: usage.usage?.bi_queries ?? 0, max: usage.plan?.limits?.max_monthly_bi_queries ?? 200 },
                    ].map(m => {
                      const pct = Math.min(100, Math.round((Number(m.cur) / Math.max(1, Number(m.max))) * 100));
                      return (
                        <div key={m.label} className="bg-white border border-border rounded p-2.5 space-y-1">
                          <p className="text-[10px] text-muted-foreground uppercase">{m.label}</p>
                          <p className="text-xs font-mono font-semibold">{m.cur} / {m.max}</p>
                          <div className="h-1.5 bg-muted rounded overflow-hidden">
                            <div className="h-full bg-primary" style={{ width: `${pct}%` }} />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                {plans.map(p => {
                  const isCurrent = (usage?.plan?.id || planTier) === p.id;
                  return (
                    <div key={p.id} className={`border rounded-lg p-4 flex flex-col justify-between space-y-3 ${isCurrent ? "border-primary/40 bg-accent" : "border-border"}`}>
                      <div className="space-y-1.5">
                        <div className="flex items-center justify-between">
                          <h4 className="text-sm font-semibold text-foreground">{p.name}</h4>
                          {isCurrent && <CheckCircle2 className="w-4 h-4 text-primary" />}
                        </div>
                        <p className="text-xl font-bold text-foreground">${p.price_monthly_usd}<span className="text-xs font-normal text-muted-foreground">/mo</span></p>
                        <ul className="text-[11px] text-muted-foreground space-y-1 pt-2">
                          <li>• Max CSV: <strong>{p.max_csv_size_mb} MB</strong></li>
                          <li>• Deployments: <strong>{p.max_concurrent_deployments}</strong></li>
                          <li>• Training runs/mo: <strong>{p.max_monthly_training_runs}</strong></li>
                          <li>• Predictions/mo: <strong>{Number(p.max_monthly_predictions).toLocaleString()}</strong></li>
                        </ul>
                      </div>
                      {user && (
                        <button
                          onClick={() => handleUpgrade(p.id)}
                          disabled={isCurrent || busy}
                          className={`text-xs py-1.5 rounded font-medium flex items-center justify-center gap-1 ${
                            isCurrent
                              ? "bg-muted text-muted-foreground cursor-default"
                              : "bg-primary text-primary-foreground hover:bg-primary/90"
                          }`}
                        >
                          <ArrowUpRight className="w-3 h-3" />
                          {isCurrent ? "Current Plan" : `Switch to ${p.name}`}
                        </button>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      </DialogContent>
    </Dialog>
  );
}

