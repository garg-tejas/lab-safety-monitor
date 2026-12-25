"use client";

import { createContext, useContext, useState, useEffect, useCallback, ReactNode } from "react";
import { api } from "@/lib/api";
import { getStorageItem, setStorageItem } from "@/lib/storage";

interface DemoModeContextType {
    isDemoMode: boolean;
    setDemoMode: (enabled: boolean) => void;
    isBackendAvailable: boolean;
    checkBackendStatus: () => Promise<boolean>;
}

const DemoModeContext = createContext<DemoModeContextType | undefined>(undefined);

const DEMO_MODE_KEY = "sentinelvision_demo_mode_v1";

export function DemoModeProvider({ children }: { children: ReactNode }) {
    const [isDemoMode, setIsDemoMode] = useState(true); // Default to true
    const [isBackendAvailable, setIsBackendAvailable] = useState(false);

    const checkBackendStatus = useCallback(async (): Promise<boolean> => {
        try {
            const available = await api.isReachable();
            setIsBackendAvailable(available);
            return available;
        } catch {
            setIsBackendAvailable(false);
            return false;
        }
    }, []);

    useEffect(() => {
        const stored = getStorageItem(DEMO_MODE_KEY);

        let cancelled = false;
        // Remain in demo mode until the saved live preference is confirmed reachable.
        // This subscribes to an asynchronous backend check; state changes in its response callback.
        // eslint-disable-next-line react-hooks/set-state-in-effect
        checkBackendStatus().then((available) => {
            if (!cancelled) setIsDemoMode(!(available && stored === "false"));
        });
        return () => { cancelled = true; };
    }, [checkBackendStatus]);

    const setDemoModeValue = useCallback((enabled: boolean) => {
        setIsDemoMode(enabled);
        setStorageItem(DEMO_MODE_KEY, String(enabled));
    }, []);

    return (
        <DemoModeContext.Provider
            value={{
                isDemoMode,
                setDemoMode: setDemoModeValue,
                isBackendAvailable,
                checkBackendStatus,
            }}
        >
            {children}
        </DemoModeContext.Provider>
    );
}

export function useDemoMode() {
    const context = useContext(DemoModeContext);
    if (!context) throw new Error("useDemoMode needs DemoModeProvider");
    return context;
}
