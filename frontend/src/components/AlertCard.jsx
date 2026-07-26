import React from 'react';
import { ShieldAlert, AlertTriangle, CheckCircle, Info, User, Server, Cpu } from 'lucide-react';

export function AlertCard({ alert, onSelectEntity }) {
  const {
    entity_id,
    entity_type,
    timestamp,
    risk_score,
    anomaly_type,
    confidence,
    agreement,
    classifier_alternative,
    explanation_text,
    reason_codes,
    _ground_truth_label
  } = alert;

  // Badge Color based on Risk Score
  const getRiskColor = (score) => {
    if (score >= 0.85) return 'bg-red-500/20 text-red-400 border-red-500/30';
    if (score >= 0.60) return 'bg-amber-500/20 text-amber-400 border-amber-500/30';
    return 'bg-blue-500/20 text-blue-400 border-blue-500/30';
  };

  const getEntityTypeIcon = (type) => {
    if (type === 'service_account') return <Server className="w-4 h-4 text-purple-400" />;
    if (type === 'edge_device') return <Cpu className="w-4 h-4 text-emerald-400" />;
    return <User className="w-4 h-4 text-blue-400" />;
  };

  return (
    <div className="bg-[#111827] border border-gray-800 rounded-xl p-5 hover:border-gray-700 transition-all duration-200 shadow-lg relative overflow-hidden group">
      {/* Risk Indicator Line */}
      <div 
        className={`absolute top-0 left-0 bottom-0 w-1 ${
          risk_score >= 0.85 ? 'bg-red-500' : risk_score >= 0.60 ? 'bg-amber-500' : 'bg-blue-500'
        }`}
      />

      <div className="flex flex-wrap items-center justify-between gap-3 mb-3">
        {/* Entity Badge */}
        <div className="flex items-center space-x-2">
          {getEntityTypeIcon(entity_type)}
          <button
            onClick={() => onSelectEntity && onSelectEntity(entity_id)}
            className="font-mono text-sm font-semibold text-gray-200 hover:text-blue-400 transition-colors underline decoration-dotted"
            title="Click to view entity drill-down profile"
          >
            {entity_id}
          </button>
          <span className="text-xs px-2 py-0.5 rounded bg-gray-800 text-gray-400 border border-gray-700 uppercase tracking-wider">
            {entity_type}
          </span>
        </div>

        {/* Risk Score & Anomaly Type Badges */}
        <div className="flex items-center space-x-2">
          <span className="text-xs text-gray-400 font-mono">
            {timestamp ? new Date(timestamp).toLocaleTimeString() : ''}
          </span>
          <div className={`px-3 py-1 rounded-full text-xs font-bold border font-mono ${getRiskColor(risk_score)}`}>
            Risk Score: {(risk_score * 100).toFixed(1)}%
          </div>
        </div>
      </div>

      {/* Attack Category & Rule Agreement Status */}
      <div className="flex items-center space-x-2 mb-3">
        <span className="px-2.5 py-1 rounded-md text-xs font-bold bg-red-500/10 text-red-400 border border-red-500/20 uppercase tracking-wide flex items-center gap-1.5">
          <ShieldAlert className="w-3.5 h-3.5" />
          {anomaly_type ? anomaly_type.replace(/_/g, ' ') : 'Flagged Anomaly'}
        </span>

        {agreement === true && (
          <span className="text-xs px-2 py-0.5 rounded bg-emerald-500/10 text-emerald-400 border border-emerald-500/20 flex items-center gap-1">
            <CheckCircle className="w-3 h-3" /> Rule Verified
          </span>
        )}
        {agreement === false && (
          <span className="text-xs px-2 py-0.5 rounded bg-amber-500/10 text-amber-400 border border-amber-500/20 flex items-center gap-1" title={`Rule Disagreement: Classifier predicted ${classifier_alternative}`}>
            <AlertTriangle className="w-3 h-3" /> Disagreement (Alt: {classifier_alternative})
          </span>
        )}
        {agreement === null && (
          <span className="text-xs px-2 py-0.5 rounded bg-purple-500/10 text-purple-400 border border-purple-500/20 flex items-center gap-1">
            <Info className="w-3 h-3" /> Contextual Pattern
          </span>
        )}

        {/* Ground Truth Verification Badge */}
        {_ground_truth_label && (() => {
          const gt = _ground_truth_label;
          const isTP = gt !== 'normal' && anomaly_type;
          const isFP = gt === 'normal';
          const typeMatch = gt === anomaly_type;
          if (isTP && typeMatch) {
            return (
              <span className="text-xs px-2 py-0.5 rounded bg-emerald-600/20 text-emerald-300 border border-emerald-500/30 flex items-center gap-1 font-semibold" title={`Ground truth: ${gt}`}>
                ✓ True Positive — {gt.replace(/_/g, ' ')}
              </span>
            );
          } else if (isTP && !typeMatch) {
            return (
              <span className="text-xs px-2 py-0.5 rounded bg-yellow-600/20 text-yellow-300 border border-yellow-500/30 flex items-center gap-1" title={`Ground truth: ${gt}, Predicted: ${anomaly_type}`}>
                ⚠ Detected (GT: {gt.replace(/_/g, ' ')})
              </span>
            );
          } else if (isFP) {
            return (
              <span className="text-xs px-2 py-0.5 rounded bg-red-600/20 text-red-300 border border-red-500/30 flex items-center gap-1" title="Ground truth: normal">
                ✗ False Positive (GT: normal)
              </span>
            );
          }
          return null;
        })()}
      </div>

      {/* Analyst Explanation Text */}
      <p className="text-sm text-gray-300 mb-3 bg-gray-900/50 p-2.5 rounded-lg border border-gray-800/80 leading-relaxed">
        {explanation_text || 'Anomalous deviation detected across multiple baseline features.'}
      </p>

      {/* SHAP / Stage 1 Reason Code Tags */}
      {reason_codes && reason_codes.length > 0 && (
        <div className="flex flex-wrap items-center gap-2 pt-2 border-t border-gray-800/60">
          <span className="text-xs text-gray-500 font-semibold uppercase tracking-wider">Reason Codes:</span>
          {reason_codes.map(([featName, contrib], idx) => (
            <span
              key={idx}
              className="text-xs px-2.5 py-1 rounded bg-gray-800 text-gray-300 border border-gray-700 font-mono flex items-center gap-1"
            >
              <span>{featName}</span>
              <span className="text-blue-400 font-bold">({(contrib * 100).toFixed(0)}%)</span>
            </span>
          ))}
        </div>
      )}
    </div>
  );
}
