"use client";

import { useQuery } from "@tanstack/react-query";
import api from "@/lib/api";
import {
  demoStats,
  demoTimeline,
  demoPPEBreakdown,
  getDemoPersons,
  getDemoRecentViolations,
} from "@/lib/demo-data";
import { useDemoMode } from "@/providers/demo-context";

export const queryKeys = {
  stats: {
    summary: ["stats", "summary"] as const,
    timeline: (days: number) => ["stats", "timeline", days] as const,
    byPPE: ["stats", "by-ppe"] as const,
  },
  events: {
    recentViolations: (limit: number) => ["events", "recent", limit] as const,
  },
  persons: {
    all: ["persons"] as const,
    list: (page: number, pageSize: number) => ["persons", "list", page, pageSize] as const,
  },
};

// ============ Stats Queries ============

export function useSummaryStats() {
  const { isDemoMode } = useDemoMode();

  return useQuery({
    queryKey: [...queryKeys.stats.summary, isDemoMode],
    queryFn: () => isDemoMode ? Promise.resolve(demoStats) : api.getSummaryStats(),
    refetchInterval: isDemoMode ? false : 30000,
  });
}

export function useViolationTimeline(days: number = 7) {
  const { isDemoMode } = useDemoMode();

  return useQuery({
    queryKey: [...queryKeys.stats.timeline(days), isDemoMode],
    queryFn: () => isDemoMode ? Promise.resolve(demoTimeline) : api.getViolationTimeline(days),
    staleTime: 60000,
  });
}

export function useViolationsByPPE() {
  const { isDemoMode } = useDemoMode();

  return useQuery({
    queryKey: [...queryKeys.stats.byPPE, isDemoMode],
    queryFn: () => isDemoMode ? Promise.resolve(demoPPEBreakdown) : api.getViolationsByPPE(),
    staleTime: 60000,
  });
}

// ============ Events Queries ============

export function useRecentViolations(limit: number = 10) {
  const { isDemoMode } = useDemoMode();

  return useQuery({
    queryKey: [...queryKeys.events.recentViolations(limit), isDemoMode],
    queryFn: () => isDemoMode ? Promise.resolve(getDemoRecentViolations(limit)) : api.getRecentViolations(limit),
    refetchInterval: isDemoMode ? false : 30000,
  });
}

// ============ Persons Queries ============

export function usePersons(page: number = 1, pageSize: number = 20) {
  const { isDemoMode } = useDemoMode();

  return useQuery({
    queryKey: [...queryKeys.persons.list(page, pageSize), isDemoMode],
    queryFn: () => isDemoMode ? Promise.resolve(getDemoPersons(page, pageSize)) : api.getPersons(page, pageSize),
  });
}

// ============ Combined Dashboard Query ============

export function useDashboardData() {
  const stats = useSummaryStats();
  const violations = useRecentViolations(5);
  const timeline = useViolationTimeline(7);
  const ppeBreakdown = useViolationsByPPE();

  return {
    stats: stats.data,
    violations: violations.data,
    timeline: timeline.data,
    ppeBreakdown: ppeBreakdown.data,
    isLoading:
      stats.isLoading ||
      violations.isLoading ||
      timeline.isLoading ||
      ppeBreakdown.isLoading,
    isRefetching:
      stats.isRefetching ||
      violations.isRefetching ||
      timeline.isRefetching ||
      ppeBreakdown.isRefetching,
    error: stats.error || violations.error || timeline.error || ppeBreakdown.error,
    refetch: () => {
      stats.refetch();
      violations.refetch();
      timeline.refetch();
      ppeBreakdown.refetch();
    },
  };
}
