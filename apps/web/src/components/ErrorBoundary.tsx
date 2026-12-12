import { Component, type ReactNode } from "react";

interface State { error: Error | null }

/** Contains a crash to the page that caused it, so the console shell and navigation keep working. */
export default class ErrorBoundary extends Component<{ children: ReactNode; resetKey?: string }, State> {
  state: State = { error: null };

  static getDerivedStateFromError(error: Error): State {
    return { error };
  }

  componentDidUpdate(prev: { resetKey?: string }) {
    if (prev.resetKey !== this.props.resetKey && this.state.error) this.setState({ error: null });
  }

  render() {
    if (!this.state.error) return this.props.children;
    return (
      <div className="banner bad">
        <b>This page failed to render.</b>
        <pre className="log" style={{ marginTop: 8, background: "transparent" }}>{this.state.error.message}</pre>
        <button className="btn ghost sm" onClick={() => this.setState({ error: null })}>Try again</button>
      </div>
    );
  }
}
