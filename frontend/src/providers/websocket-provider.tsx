"use client";

import React, { createContext, useContext, useEffect, useState } from "react";
import { api } from "@/lib/api";
import { useDemoMode } from "@/providers/demo-context";

// Define types for our WebSocket messages
export type AlertMessage = {
  type: "violation" | "system";
  title: string;
  message: string;
  timestamp: string;
  severity: "info" | "warning" | "error";
  // Violation-specific fields (from backend)
  event_id?: string;
  person_id?: string;
  missing_ppe?: string[];
  actions?: string[];
};

type WebSocketContextType = {
  isConnected: boolean;
  lastMessage: AlertMessage | null;
  recentAlerts: { message: AlertMessage; receivedAt: number }[];
};

const WebSocketContext = createContext<WebSocketContextType>({
  isConnected: false,
  lastMessage: null,
  recentAlerts: [],
});

export function useWebSocket() {
  return useContext(WebSocketContext);
}

export function WebSocketProvider({ children }: { children: React.ReactNode }) {
  const { isDemoMode } = useDemoMode();
  const [isConnected, setIsConnected] = useState(false);
  const [lastMessage, setLastMessage] = useState<AlertMessage | null>(null);
  const [recentAlerts, setRecentAlerts] = useState<{ message: AlertMessage; receivedAt: number }[]>([]);

  useEffect(() => {
    if (isDemoMode) return;
    let socket: WebSocket | null = null;
    let retry: ReturnType<typeof setTimeout> | undefined;
    let attempt = 0;
    let closed = false;

    const connect = () => {
      socket = new WebSocket(api.getAlertSocketUrl());
      socket.onopen = () => {
        attempt = 0;
        setIsConnected(true);
      };
      socket.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);
          setLastMessage(data);
          if (data.type === "violation") {
            setRecentAlerts((previous) => [{ message: data, receivedAt: Date.now() }, ...previous].slice(0, 20));
          }
        } catch (e) {
          console.error("Failed to parse WS message", e);
        }
      };
      socket.onclose = () => {
        setIsConnected(false);
        if (closed) return;
        retry = setTimeout(connect, Math.min(30_000, 1000 * 2 ** attempt)); // 1 s, 2 s, 4 s ... 30 s
        attempt += 1;
      };
    };

    connect();
    return () => {
      closed = true;
      clearTimeout(retry);
      socket?.close();
    };
  }, [isDemoMode]);

  return (
    <WebSocketContext.Provider value={{ isConnected: !isDemoMode && isConnected, lastMessage: isDemoMode ? null : lastMessage, recentAlerts: isDemoMode ? [] : recentAlerts }}>
      {children}
    </WebSocketContext.Provider>
  );
}
