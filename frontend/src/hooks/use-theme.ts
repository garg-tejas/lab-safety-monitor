import { useSyncExternalStore } from "react";
import { STORAGE_KEYS, getStorageItem, setStorageItem } from "@/lib/storage";

export type Theme = "light" | "dark" | "system";

const DEFAULT_THEME: Theme = "dark";
const systemDark = () => window.matchMedia("(prefers-color-scheme: dark)");
const listeners = new Set<() => void>();
let current: Theme | undefined;

function readTheme(): Theme {
  if (!current) {
    const stored = getStorageItem(STORAGE_KEYS.THEME);
    current = stored === "light" || stored === "system" ? stored : DEFAULT_THEME;
  }
  return current;
}

function setTheme(theme: Theme) {
  current = theme;
  setStorageItem(STORAGE_KEYS.THEME, theme);
  listeners.forEach((listener) => listener());
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  systemDark().addEventListener("change", listener);
  return () => {
    listeners.delete(listener);
    systemDark().removeEventListener("change", listener);
  };
}

const readIsDark = () => (readTheme() === "system" ? systemDark().matches : readTheme() === "dark");

/** The one copy of the theme, shared by the sidebar and the Settings page. */
export function useTheme() {
  const theme = useSyncExternalStore(subscribe, readTheme, () => DEFAULT_THEME);
  const isDark = useSyncExternalStore(subscribe, readIsDark, () => true);
  return { theme, isDark, setTheme };
}
