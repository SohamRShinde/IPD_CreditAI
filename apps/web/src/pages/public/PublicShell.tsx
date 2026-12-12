import type { ReactNode } from "react";
import { Link } from "react-router-dom";
import { Icon, Logo } from "../../components/Icon";
import { useTheme } from "../../lib/theme";

export default function PublicShell({ children }: { children: ReactNode }) {
  const { toggle } = useTheme();
  return (
    <div className="public">
      <nav className="public-nav">
        <Link to="/" className="brand" style={{ padding: 0, color: "var(--ink)", textDecoration: "none" }}>
          <Logo />
          <div>CreditAI<small>Personal loans, decided in seconds</small></div>
        </Link>
        <div className="spacer" />
        <Link to="/apply" className="btn sm">Apply now</Link>
        <Link to="/admin" className="btn ghost sm">Staff login</Link>
        <button className="iconbtn" aria-label="Toggle theme" onClick={toggle}><Icon name="moon" /></button>
      </nav>
      <main>{children}</main>
      <footer className="site">
        CreditAI is an academic prototype (IPD-II, DJSCE). No real credit is offered and no bureau is contacted.
      </footer>
    </div>
  );
}
