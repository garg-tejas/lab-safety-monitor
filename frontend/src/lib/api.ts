import { STORAGE_KEYS, getStorageItem } from './storage';

const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

/** Media elements and WebSockets cannot send headers, so the key goes in the query string. */
function withKey(url: string): string {
  const key = getStorageItem(STORAGE_KEYS.API_KEY);
  return key ? `${url}?api_key=${encodeURIComponent(key)}` : url;
}

function keyHeader(): Record<string, string> {
  const key = getStorageItem(STORAGE_KEYS.API_KEY);
  return key ? { 'X-API-Key': key } : {};
}

export interface SummaryStats {
  total_events: number;
  today_events: number;
  total_persons: number;
  compliance_rate: number;
  last_updated: string;
}

export interface ComplianceEvent {
  id: string;
  person_id: string | null;
  timestamp: string;
  video_source: string | null;
  frame_number?: number;
  detected_ppe: string[];
  missing_ppe: string[];
  action_violations?: string[];  // Drinking/Eating violations
  // Event deduplication fields
  start_frame?: number | null;
  end_frame?: number | null;
  end_timestamp?: string | null;
  duration_frames?: number;
  is_ongoing?: boolean;
  start_seconds?: number | null;
  end_seconds?: number | null;
  has_snapshot?: boolean;
}

export interface Person {
  id: string;
  name: string | null;
  first_seen: string;
  last_seen: string;
  violation_count: number;
  compliance_rate: number | null; // null until frames were counted for this person
}

export interface TimelineData {
  date: string;
  violations: number;
}

export interface PPEBreakdown {
  ppe_type: string;
  count: number;
}

export interface ProcessingJob {
  id: string;
  video_path: string;
  filename: string;
  status: 'pending' | 'processing' | 'completed' | 'failed';
  progress: number;
  total_frames: number;
  processed_frames: number;
  violations_count: number;
  persons_count: number;
  unique_events?: number;  // Deduplicated event count
  error: string | null;
  output_video: string | null;
}

export interface VideoFile {
  filename: string;
  size_mb: number;
}

class ApiClient {
  private baseUrl: string;

  constructor(baseUrl: string = API_BASE_URL) {
    this.baseUrl = baseUrl;
  }

  private async fetch<T>(endpoint: string, options?: RequestInit): Promise<T> {
    const response = await fetch(`${this.baseUrl}${endpoint}`, {
      ...options,
      headers: {
        'Content-Type': 'application/json',
        ...keyHeader(),
        ...options?.headers,
      },
    });

    if (response.status === 401) {
      throw new Error('The API key is missing or wrong. Set it on the Settings page.');
    }
    if (!response.ok) {
      throw new Error(`API Error: ${response.status} ${response.statusText}`);
    }

    return response.json();
  }

  /** Whether a backend answers. /health needs no key, so a missing key is not mistaken for "offline". */
  async isReachable(): Promise<boolean> {
    const response = await fetch(`${this.baseUrl}/health`, { signal: AbortSignal.timeout(3000) });
    return response.ok;
  }

  // Stats endpoints
  async getSummaryStats(): Promise<SummaryStats> {
    return this.fetch<SummaryStats>('/api/stats/summary');
  }

  async getViolationTimeline(days: number = 7): Promise<TimelineData[]> {
    return this.fetch<TimelineData[]>(`/api/stats/timeline?days=${days}`);
  }

  async getViolationsByPPE(): Promise<PPEBreakdown[]> {
    return this.fetch<PPEBreakdown[]>('/api/stats/by-ppe');
  }

  // Events endpoints
  async getRecentViolations(limit: number = 10): Promise<ComplianceEvent[]> {
    return this.fetch<ComplianceEvent[]>(`/api/events/recent/violations?limit=${limit}`);
  }

  // Persons endpoints
  async getPersons(page: number = 1, pageSize: number = 20): Promise<{ persons: Person[]; total: number }> {
    return this.fetch(`/api/persons?page=${page}&page_size=${pageSize}`);
  }

  async updatePerson(personId: string, name: string | null): Promise<Person> {
    return this.fetch<Person>(`/api/persons/${personId}`, {
      method: 'PATCH',
      body: JSON.stringify({ name }),
    });
  }

  // Video processing endpoints
  async uploadVideo(file: File): Promise<{ message: string; filename: string }> {
    const formData = new FormData();
    formData.append('file', file);

    const response = await fetch(`${this.baseUrl}/api/stream/upload`, {
      method: 'POST',
      headers: keyHeader(),
      body: formData,
    });

    if (!response.ok) {
      throw new Error(`Upload failed: ${response.status}`);
    }

    return response.json();
  }

  async startProcessing(videoPath: string): Promise<{ message: string; job_id: string; video_path: string }> {
    return this.fetch('/api/stream/process', {
      method: 'POST',
      body: JSON.stringify({ video_path: videoPath }),
    });
  }

  async getProcessingJobs(): Promise<{ jobs: ProcessingJob[] }> {
    return this.fetch<{ jobs: ProcessingJob[] }>('/api/stream/jobs');
  }

  async getUploadedVideos(): Promise<{ videos: VideoFile[] }> {
    return this.fetch<{ videos: VideoFile[] }>('/api/stream/videos');
  }

  async deleteVideo(filename: string): Promise<{ message: string }> {
    return this.fetch<{ message: string }>(`/api/stream/videos/${encodeURIComponent(filename)}`, {
      method: 'DELETE',
    });
  }

  getProcessedVideoUrl(jobId: string): string {
    return withKey(`${this.baseUrl}/api/stream/processed/${jobId}`);
  }

  // Get the URL for streaming the processed video as MJPEG
  getProcessedVideoStreamUrl(jobId: string): string {
    return withKey(`${this.baseUrl}/api/stream/processed/${jobId}/stream`);
  }

  getLiveFeedUrl(): string {
    return withKey(`${this.baseUrl}/api/stream/live/feed`);
  }

  getSnapshotUrl(eventId: string): string {
    return withKey(`${this.baseUrl}/api/events/${eventId}/snapshot`);
  }

  getAlertSocketUrl(): string {
    return withKey(`${this.baseUrl.replace(/^http/, 'ws')}/api/ws`);
  }
}

export const api = new ApiClient();
export default api;
