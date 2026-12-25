"use client";

import { useState, useSyncExternalStore } from "react";
import { motion } from "framer-motion";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { PageHeader } from "@/components/page-header";
import { MotionWrapper } from "@/components/motion-wrapper";
import { useTheme, type Theme } from "@/hooks/use-theme";
import {
  Settings,
  Palette,
  Monitor,
  Moon,
  Sun,
  Save,
  Server,
} from "lucide-react";
import { toast } from "sonner";
import {
  STORAGE_KEYS,
  getStorageItem,
  setStorageItem,
  removeStorageItem,
} from "@/lib/storage";

const noSubscription = () => () => {};
const readApiKey = () => getStorageItem(STORAGE_KEYS.API_KEY) ?? "";

export default function SettingsPage() {
  const { theme, setTheme } = useTheme();
  const storedKey = useSyncExternalStore(noSubscription, readApiKey, () => "");
  const [editedKey, setEditedKey] = useState<string | null>(null);
  const apiKey = editedKey ?? storedKey;

  const handleThemeChange = (newTheme: Theme) => {
    setTheme(newTheme);
    toast.success("Theme Updated", {
      description: `Switched to ${newTheme} mode`,
    });
  };

  const handleSaveSettings = () => {
    const keyChanged = apiKey !== storedKey;
    const saved = apiKey ? setStorageItem(STORAGE_KEYS.API_KEY, apiKey) : removeStorageItem(STORAGE_KEYS.API_KEY);
    if (saved && keyChanged) {
      window.location.reload(); // reconnect the alert socket and refetch with the new key
      return;
    }

    if (saved) {
      toast.success("Settings Saved", {
        description: "Your preferences have been saved successfully",
        icon: <Save className="w-4 h-4" />,
      });
    } else {
      toast.error("Failed to Save Settings", {
        description: "Could not save preferences. Storage may be disabled.",
      });
    }
  };

  return (
    <MotionWrapper className="space-y-8">
      <PageHeader
        title="Settings"
        description="Customize your experience"
        action={
          <div className="flex items-center gap-2">
            <motion.div whileHover={{ scale: 1.05 }} whileTap={{ scale: 0.95 }}>
              <Button size="sm" onClick={handleSaveSettings}>
                <Save className="w-4 h-4 mr-2" />
                Save Changes
              </Button>
            </motion.div>
          </div>
        }
      />

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Appearance Section */}
        <motion.div
          initial={{ opacity: 0, x: -20 }}
          animate={{ opacity: 1, x: 0 }}
          transition={{ delay: 0.2 }}
        >
          <Card variant="glass" hover>
            <CardHeader>
              <CardTitle className="flex items-center gap-3">
                <motion.div
                  whileHover={{ scale: 1.1, rotate: 10 }}
                  className="flex items-center justify-center w-10 h-10 rounded-xl bg-primary/10"
                >
                  <Palette className="w-5 h-5 text-primary" />
                </motion.div>
                <div>
                  <span>Appearance</span>
                  <CardDescription className="mt-0.5">
                    Customize how SentinelVision looks
                  </CardDescription>
                </div>
              </CardTitle>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="space-y-3">
                <p className="text-sm font-medium text-muted-foreground">Theme</p>
                <div className="grid grid-cols-3 gap-3">
                  {[
                    { value: "light", label: "Light", icon: Sun },
                    { value: "dark", label: "Dark", icon: Moon },
                    { value: "system", label: "System", icon: Monitor },
                  ].map(({ value, label, icon: Icon }) => (
                    <motion.button
                      key={value}
                      whileHover={{ scale: 1.02 }}
                      whileTap={{ scale: 0.98 }}
                      onClick={() => handleThemeChange(value as Theme)}
                      className={`flex flex-col items-center gap-2 p-4 rounded-xl border transition-all duration-200 ${theme === value
                        ? "border-primary bg-primary/10 text-primary"
                        : "border-border hover:border-primary/50"
                        }`}
                    >
                      <Icon className="w-5 h-5" />
                      <span className="text-xs font-medium">{label}</span>
                    </motion.button>
                  ))}
                </div>
              </div>
            </CardContent>
          </Card>
        </motion.div>

        {/* Backend Section */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.4 }}
        >
          <Card variant="glass" hover>
            <CardHeader>
              <CardTitle className="flex items-center gap-3">
                <motion.div
                  whileHover={{ scale: 1.1 }}
                  className="flex items-center justify-center w-10 h-10 rounded-xl bg-success/10"
                >
                  <Server className="w-5 h-5 text-success" />
                </motion.div>
                <div>
                  <span>Backend</span>
                  <CardDescription className="mt-0.5">
                    How this dashboard reaches the API
                  </CardDescription>
                </div>
              </CardTitle>
            </CardHeader>
            <CardContent className="space-y-4">
              <label className="block space-y-2">
                <span className="text-sm font-medium">API key</span>
                <input
                  type="password"
                  autoComplete="off"
                  value={apiKey}
                  onChange={(event) => setEditedKey(event.target.value)}
                  placeholder="Only needed if the backend sets API_KEY"
                  className="w-full rounded-lg border border-border bg-background px-3 py-2 text-sm"
                />
                <span className="block text-xs text-muted-foreground">Stored in this browser only.</span>
              </label>
            </CardContent>
          </Card>
        </motion.div>

        {/* About Section */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.5 }}
        >
          <Card variant="glass" hover>
            <CardHeader>
              <CardTitle className="flex items-center gap-3">
                <motion.div
                  whileHover={{ scale: 1.1, rotate: 360 }}
                  transition={{ duration: 0.5 }}
                  className="flex items-center justify-center w-10 h-10 rounded-xl bg-info/10"
                >
                  <Settings className="w-5 h-5 text-info" />
                </motion.div>
                <div>
                  <span>About</span>
                  <CardDescription className="mt-0.5">
                    System information
                  </CardDescription>
                </div>
              </CardTitle>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="flex items-center justify-between p-4 rounded-xl bg-muted/30">
                <div>
                  <p className="font-medium text-sm">Lab Safety</p>
                  <p className="text-xs text-muted-foreground mt-0.5">
                    AI-powered safety compliance monitoring
                  </p>
                </div>
                <Badge variant="info">v1.0.0</Badge>
              </div>
              <div className="grid grid-cols-2 gap-3">
                <div className="p-3 rounded-xl bg-muted/30 text-center">
                  <p className="text-2xl font-bold text-primary">YOLOv11</p>
                  <p className="text-xs text-muted-foreground">PPE Detection</p>
                </div>
                <div className="p-3 rounded-xl bg-muted/30 text-center">
                  <p className="text-2xl font-bold text-success">SAM3</p>
                  <p className="text-xs text-muted-foreground">Segmentation</p>
                </div>
              </div>
            </CardContent>
          </Card>
        </motion.div>
      </div>
    </MotionWrapper>
  );
}
