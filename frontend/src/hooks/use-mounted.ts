import { useSyncExternalStore } from "react";

const subscribeToHydration = () => () => {};
const clientSnapshot = () => true;
const serverSnapshot = () => false;

/**
 * Hook to track if component is mounted.
 * Useful for SSR-safe animations and avoiding hydration mismatches.
 */
export function useMounted(): boolean {
  return useSyncExternalStore(subscribeToHydration, clientSnapshot, serverSnapshot);
}
