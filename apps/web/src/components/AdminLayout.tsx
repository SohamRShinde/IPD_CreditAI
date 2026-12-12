import { Suspense, useEffect, useState } from "react";
import { NavLink, Navigate, Outlet, useLocation } from "react-router-dom";
import { useAuth } from "../lib/auth";
import { useTheme } from "../lib/theme";
import ErrorBoundary from "./ErrorBoundary";
import { Icon, Logo } from "./Icon";
import { Loading } from "./ui";

const NAV: { group: string; items: { to: string; label: string; icon: string; perm?: string }[] }[] = [
  { group: "Operations", items: [
    { to: "/admin", label: "Overview", icon: "dashboard" },
    { to: "/admin/applications", label: "Applications", icon: "inbox" },
    { to: "/admin/lab", label: "Decision lab", icon: "flask", perm: "simulate" },
  ] },
  { group: "Models", items: [
    { to: "/admin/models", label: "Model registry", icon: "cube", perm: "models:read" },
    { to: "/admin/graph", label: "Graph explorer", icon: "graph" },
    { to: "/admin/monitoring", label: "Monitoring", icon: "pulse", perm: "monitoring:read" },
    { to: "/admin/fairness", label: "Fairness", icon: "scale", perm: "monitoring:read" },
  ] },
  { group: "Governance", items: [
    { to: "/admin/audit", label: "Audit log", icon: "list", perm: "audit:read" },
    { to: "/admin/system", label: "System", icon: "server", perm: "models:read" },
  ] },
];

const ROLE_LABEL: Record<string, string> = { admin: "Administrator", underwriter: "Underwriter", risk_analyst: "Risk analyst" };

export default function AdminLayout() {
  const { user, loading, logout, can } = useAuth();
  const { toggle } = useTheme();
  const [open, setOpen] = useState(false);
  const loc = useLocation();
  useEffect(() => setOpen(false), [loc.pathname]);

  if (loading) return <div className="empty">Loading…</div>;
  if (!user) return <Navigate to="/admin/login" replace state={{ from: loc.pathname }} />;

  return (
    <div className="admin">
      <aside className={`sidebar ${open ? "open" : ""}`}>
        <div className="brand"><Logo /><div>CreditAI<small>Underwriting console</small></div></div>
        {NAV.map((g) => (
          <div key={g.group}>
            <div className="nav-group">{g.group}</div>
            {g.items.filter((i) => !i.perm || can(i.perm)).map((i) => (
              <NavLink key={i.to} to={i.to} end={i.to === "/admin"} className={({ isActive }) => `nav-link ${isActive ? "active" : ""}`}>
                <Icon name={i.icon} />{i.label}
              </NavLink>
            ))}
          </div>
        ))}
        <div className="sidebar-foot">
          <div style={{ color: "var(--ink)", fontWeight: 600 }}>{user.name}</div>
          <div>{ROLE_LABEL[user.role]}</div>
          <div className="row" style={{ marginTop: 8 }}>
            <button className="btn ghost sm" onClick={logout}><Icon name="logout" size={14} />Sign out</button>
          </div>
        </div>
      </aside>
      <div className="main">
        <div className="topbar">
          <button className="iconbtn menu-btn" aria-label="Open menu" onClick={() => setOpen(!open)}><Icon name="menu" /></button>
          <span className="muted small mono">{loc.pathname}</span>
          <div className="spacer" />
          <a className="btn ghost sm" href="/" target="_blank" rel="noreferrer">Customer site</a>
          <button className="iconbtn" aria-label="Toggle theme" onClick={toggle}><Icon name="moon" /></button>
        </div>
        {/* Suspense here keeps the shell on screen while a lazily loaded page chunk arrives */}
        <div className="content"><ErrorBoundary resetKey={loc.pathname}><Suspense fallback={<Loading rows={4} />}><Outlet /></Suspense></ErrorBoundary></div>
      </div>
    </div>
  );
}
