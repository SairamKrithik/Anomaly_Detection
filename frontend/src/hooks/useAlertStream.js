import { useState, useEffect, useRef, useCallback } from 'react';
import { getWsUrl, getApiBaseUrl } from '../api';

export function useAlertStream() {
  const [alerts, setAlerts] = useState([]);
  const [latestEvent, setLatestEvent] = useState(null);
  const [status, setStatus] = useState('connecting'); // 'connecting' | 'connected' | 'reconnecting' | 'disconnected'
  const [eventStats, setEventStats] = useState({
    totalEvents: 0,
    flaggedAlerts: 0,
    byAttackType: {},
    truePositives: 0,
    falsePositives: 0,
    missedAttacks: 0
  });
  const [isStreaming, setIsStreaming] = useState(false);

  const wsRef = useRef(null);
  const reconnectTimeoutRef = useRef(null);
  const reconnectAttemptsRef = useRef(0);
  const isPausedRef = useRef(false);

  const connect = useCallback(() => {
    const wsUrl = getWsUrl();
    console.log(`[WebSocket] Connecting to ${wsUrl}...`);
    setStatus(reconnectAttemptsRef.current > 0 ? 'reconnecting' : 'connecting');

    try {
      const ws = new WebSocket(wsUrl);
      wsRef.current = ws;

      ws.onopen = () => {
        console.log('[WebSocket] Connection established.');
        setStatus('connected');
        reconnectAttemptsRef.current = 0;
      };

      ws.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);
          setLatestEvent(data);

          setEventStats((prev) => {
            const isAlert = data.risk_score >= 0.50;
            const gt = data._ground_truth_label || 'normal';
            const isActualAttack = gt !== 'normal';
            const newStats = { ...prev, totalEvents: prev.totalEvents + 1 };
            if (isAlert) {
              newStats.flaggedAlerts += 1;
              const atype = data.anomaly_type || 'unclassified';
              newStats.byAttackType = {
                ...prev.byAttackType,
                [atype]: (prev.byAttackType[atype] || 0) + 1
              };
              // Ground truth tracking
              if (isActualAttack) {
                newStats.truePositives = prev.truePositives + 1;
              } else {
                newStats.falsePositives = prev.falsePositives + 1;
              }
            } else if (isActualAttack) {
              // Not flagged but was actually an attack
              newStats.missedAttacks = prev.missedAttacks + 1;
            }
            return newStats;
          });

          // Only keep flagged alerts in the live ranked queue
          if (data.risk_score >= 0.50) {
            setAlerts((prevAlerts) => {
              // Check if alert id or timestamp duplicate
              const exists = prevAlerts.some(
                (a) => a.entity_id === data.entity_id && a.timestamp === data.timestamp
              );
              if (exists) return prevAlerts;

              // Insert and sort by risk_score descending (top-k budget order)
              const updated = [data, ...prevAlerts];
              updated.sort((a, b) => b.risk_score - a.risk_score);
              return updated.slice(0, 250); // keep top 250 ranked alerts in live view
            });
          }
        } catch (e) {
          console.error('[WebSocket] Error parsing message payload:', e);
        }
      };

      ws.onerror = (error) => {
        console.warn('[WebSocket] Connection error:', error);
      };

      ws.onclose = (event) => {
        console.log(`[WebSocket] Connection closed (code: ${event.code}).`);
        if (isPausedRef.current) {
          setStatus('paused');
          return;
        }
        setStatus('reconnecting');
        
        // Automatic exponential backoff reconnection
        const delay = Math.min(30000, 1000 * Math.pow(2, reconnectAttemptsRef.current));
        reconnectAttemptsRef.current += 1;
        
        reconnectTimeoutRef.current = setTimeout(() => {
          connect();
        }, delay);
      };
    } catch (err) {
      console.error('[WebSocket] Exception during connection:', err);
      setStatus('disconnected');
    }
  }, []);

  useEffect(() => {
    connect();
    // Fetch initial backend streaming state
    fetch(`${getApiBaseUrl()}/health`)
      .then((res) => res.json())
      .then((data) => {
        if (data && typeof data.is_streaming === 'boolean') {
          setIsStreaming(data.is_streaming);
        }
      })
      .catch((err) => console.warn('Could not fetch initial stream state:', err));

    return () => {
      if (reconnectTimeoutRef.current) clearTimeout(reconnectTimeoutRef.current);
      if (wsRef.current) wsRef.current.close();
    };
  }, [connect]);

  const startStream = useCallback(async () => {
    try {
      await fetch(`${getApiBaseUrl()}/stream/start`, { method: 'POST' });
      setIsStreaming(true);
    } catch (err) {
      console.error('Failed to start stream API:', err);
    }
    isPausedRef.current = false;
    if (!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) {
      if (reconnectTimeoutRef.current) clearTimeout(reconnectTimeoutRef.current);
      reconnectAttemptsRef.current = 0;
      connect();
    }
  }, [connect]);

  const pauseStream = useCallback(async () => {
    try {
      await fetch(`${getApiBaseUrl()}/stream/pause`, { method: 'POST' });
      setIsStreaming(false);
    } catch (err) {
      console.error('Failed to pause stream API:', err);
    }
    isPausedRef.current = true;
  }, []);

  const resetStream = useCallback(async () => {
    try {
      await fetch(`${getApiBaseUrl()}/reset`, { method: 'POST' });
      setIsStreaming(false);
    } catch (err) {
      console.error('Failed to call reset API:', err);
    }
    setAlerts([]);
    setLatestEvent(null);
    setEventStats({
      totalEvents: 0,
      flaggedAlerts: 0,
      byAttackType: {},
      truePositives: 0,
      falsePositives: 0,
      missedAttacks: 0
    });
    isPausedRef.current = false;
    if (!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) {
      if (reconnectTimeoutRef.current) clearTimeout(reconnectTimeoutRef.current);
      reconnectAttemptsRef.current = 0;
      connect();
    }
  }, [connect]);

  const reconnect = () => {
    startStream();
  };

  return { alerts, latestEvent, status, eventStats, isStreaming, reconnect, startStream, pauseStream, resetStream, setAlerts };
}
