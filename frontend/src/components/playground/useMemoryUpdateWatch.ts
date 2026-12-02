import { useCallback, useEffect, useRef } from 'react';

import type { ChatTransport } from './chatTransport';

/** First check right away, then every 3 s for 2 minutes (an extraction is one or two LLM calls). */
const MEMORY_POLL_INTERVAL_MS = 3_000;
const MEMORY_POLL_ATTEMPTS = 40;

function isNewer(stamp: string | null, baseline: string | null): boolean {
  return stamp !== null && (baseline === null || Date.parse(stamp) > Date.parse(baseline));
}

/**
 * After a turn that scheduled a memory extraction, asks the backend for the conversation's `memory_updated_at`
 * until it moves past `baseline` (then calls `onUpdated` once) or the time runs out. One watch at a time: a newer
 * turn replaces the previous one. Stops on unmount (the playground remounts the chat on every conversation switch).
 * A no-op for transports without `memory` (App Chat).
 */
export function useMemoryUpdateWatch(transport: ChatTransport) {
  const stopRef = useRef<(() => void) | null>(null);
  useEffect(() => () => stopRef.current?.(), []);

  return useCallback(
    (conversationId: number, baseline: string | null, onUpdated: () => void) => {
      const memory = transport.memory;
      if (!memory) return;
      stopRef.current?.();
      let stopped = false;
      let timer: ReturnType<typeof setTimeout> | undefined;
      stopRef.current = () => {
        stopped = true;
        clearTimeout(timer);
      };
      const check = async (attempt: number) => {
        try {
          if (isNewer(await memory.updatedAt(conversationId), baseline)) {
            if (!stopped) onUpdated();
            return;
          }
        } catch {
          // A failed check is retried on the next tick.
        }
        if (!stopped && attempt < MEMORY_POLL_ATTEMPTS) {
          timer = setTimeout(() => void check(attempt + 1), MEMORY_POLL_INTERVAL_MS);
        }
      };
      void check(1);
    },
    [transport],
  );
}
