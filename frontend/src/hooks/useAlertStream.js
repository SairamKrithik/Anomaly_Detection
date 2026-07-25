import { useState, useEffect, useRef, useCallback } from 'react';
import { getWsUrl } from '../api';

export function useAlertStream() {
  const [alerts, setAlerts] = useState([]);
  const [latestEvent, setLatestEvent] = useState(null);
  const [status, setStatus] = useState('connecting'); // 'connecting' | 'connected' | 'reconnecting' | 'disconnected'
  const [eventStats, setEventStats] = useState({
    totalEvents: 0,
    flaggedAlerts: 0,
    byAttackType: {}
  });

  const wsRef = useRef(null);
  const reconnectTimeoutRef = useRef(null);
  const reconnectAttemptsRef = useRef(0);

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
            const isAlert = data.risk_score >= 0.35;
            const newStats = { ...prev, totalEvents: prev.totalEvents + 1 };
            if (isAlert) {
              newStats.flaggedAlerts += 1;
              const atype = data.anomaly_type || 'unclassified';
              newStats.byAttackType = {
                ...prev.byAttackType,
                [atype]: (prev.byAttackType[atype] || 0) + 1
              };
            }
            return newStats;
          });

          // Only keep flagged alerts in the live ranked queue
          if (data.risk_score >= 0.35) {
            setAlerts((prevAlerts) => {
              // Check if alert id or timestamp duplicate
              const exists = prevAlerts.some(
                (a) => a.entity_id === data.entity_id && a.timestamp === data.timestamp
              );
              if (exists) return prevAlerts;

              // Insert and sort by risk_score descending (top-k budget order)
              const updated = [data, ...prevAlerts];
              updated.sort((a, b) => b.risk_score - a.risk_score);
              return updated.slice(0, 100); // keep top 100 alerts in live view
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
    return () => {
      if (reconnectTimeoutRef.current) clearTimeout(reconnectTimeoutRef.current);
      if (wsRef.current) wsRef.current.close();
    };
  }, [connect]);

  const reconnect = () => {
    if (reconnectTimeoutRef.current) clearTimeout(reconnectTimeoutRef.current);
    if (wsRef.current) wsRef.current.close();
    reconnectAttemptsRef.current = 0;
    connect();
  };

  return { alerts, latestEvent, status, eventStats, reconnect, setAlerts };
}
