import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api/client";

type Query = Record<string, string | number | boolean | null | undefined>;

/** Fetch-on-mount hook with refetch, optional polling and stale-response protection. */
export function useApi<T>(path: string | null, query?: Query, pollMs?: number) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState<boolean>(!!path);
  const seq = useRef(0);
  const key = path ? path + JSON.stringify(query ?? {}) : null;

  const load = useCallback(async () => {
    if (!path) return;
    const my = ++seq.current;
    try {
      const d = await api<T>(path, { query });
      if (my === seq.current) {
        setData(d);
        setError(null);
      }
    } catch (e) {
      if (my === seq.current) setError((e as Error).message);
    } finally {
      if (my === seq.current) setLoading(false);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);

  useEffect(() => {
    setLoading(!!path);
    load();
    if (!pollMs) return;
    const t = setInterval(load, pollMs);
    return () => clearInterval(t);
  }, [load, pollMs, path]);

  return { data, error, loading, reload: load, setData };
}
