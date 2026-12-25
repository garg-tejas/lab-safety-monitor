/**
 * Safe localStorage utilities with versioning and error handling.
 * Handles quota exceeded, disabled storage, and incognito mode gracefully.
 */

const VERSION = "v1";

export const STORAGE_KEYS = {
  SIDEBAR_COLLAPSED: `sentinelvision:sidebar-collapsed:${VERSION}`,
  THEME: `sentinelvision:theme:${VERSION}`,
  API_KEY: `sentinelvision:api-key:${VERSION}`,
} as const;

export function getStorageItem(key: string): string | null {
  if (typeof window === "undefined") {
    return null;
  }

  try {
    return localStorage.getItem(key);
  } catch (error) {
    console.warn(`Failed to read from localStorage (key: ${key}):`, error);
    return null;
  }
}

export function setStorageItem(key: string, value: string): boolean {
  if (typeof window === "undefined") {
    return false;
  }

  try {
    localStorage.setItem(key, value);
    return true;
  } catch (error) {
    console.warn(`Failed to write to localStorage (key: ${key}):`, error);
    return false;
  }
}

export function removeStorageItem(key: string): boolean {
  if (typeof window === "undefined") {
    return false;
  }

  try {
    localStorage.removeItem(key);
    return true;
  } catch (error) {
    console.warn(`Failed to remove from localStorage (key: ${key}):`, error);
    return false;
  }
}
