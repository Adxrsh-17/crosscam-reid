import { useCallback, useState } from "react";

export interface SessionTargetRecord {
  id: number;
  name: string;
  count: number;
  enrolledAt: string;
}

const STORAGE_KEY = "crosscam_session_targets";

function readInitial(): SessionTargetRecord[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    return raw ? (JSON.parse(raw) as SessionTargetRecord[]) : [];
  } catch {
    return [];
  }
}

export function useSessionGallery() {
  const [records, setRecords] = useState<SessionTargetRecord[]>(readInitial);

  const addRecord = useCallback((item: { id: number; name: string; count: number }) => {
    setRecords((prev) => {
      const next = [
        { ...item, enrolledAt: new Date().toLocaleTimeString() },
        ...prev.filter((r) => r.id !== item.id),
      ];
      try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
      } catch {
        // ignore storage quota errors
      }
      return next;
    });
  }, []);

  const clearSessionLog = useCallback(() => {
    setRecords([]);
    try {
      localStorage.removeItem(STORAGE_KEY);
    } catch {
      // ignore
    }
  }, []);

  return { records, addRecord, clearSessionLog };
}
