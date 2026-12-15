/**
 * Hash-based URL state helper (works identically in Web dev/prod and Electron file:// builds).
 * Example URLs:
 *   #tab=map&stage=main_07-16&sub=enemies
 *   #tab=operator&sub=combat&op=char_172_svrash
 *   #tab=records&sub=scoreboard
 */

export function readUrlParams(): URLSearchParams {
  if (typeof window === "undefined") return new URLSearchParams();
  const rawHash = window.location.hash.replace(/^#\/?\??/, "");
  if (rawHash) {
    return new URLSearchParams(rawHash);
  }
  const rawSearch = window.location.search.replace(/^\?/, "");
  return new URLSearchParams(rawSearch);
}

export function getUrlParam(key: string): string | null {
  return readUrlParams().get(key);
}

export function getEnumUrlParam<T extends string>(
  key: string,
  allowed: readonly T[],
  fallback: T
): T {
  const val = getUrlParam(key);
  if (val && (allowed as readonly string[]).includes(val)) {
    return val as T;
  }
  return fallback;
}

export function updateUrlParams(
  patch: Record<string, string | null | undefined>,
  options?: { push?: boolean; clearOthers?: boolean }
): void {
  if (typeof window === "undefined") return;
  const params = options?.clearOthers ? new URLSearchParams() : readUrlParams();
  for (const [k, v] of Object.entries(patch)) {
    if (v === undefined) continue;
    if (v === null || v === "") {
      params.delete(k);
    } else {
      params.set(k, v);
    }
  }
  const qs = params.toString();
  const nextHash = qs ? `#${qs}` : "";
  if (window.location.hash === nextHash) return;

  try {
    const base = `${window.location.pathname}${window.location.search}${nextHash}`;
    if (options?.push) {
      window.history.pushState(null, "", base);
    } else {
      window.history.replaceState(null, "", base);
    }
  } catch {
    // Fallback for restricted file:// environments
    window.location.hash = nextHash;
  }
}
