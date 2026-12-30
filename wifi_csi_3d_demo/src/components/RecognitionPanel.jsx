const percent=v=>Number.isFinite(v)?(v*100).toLocaleString('vi-VN',{minimumFractionDigits:1,maximumFractionDigits:1})+'%':'—';
const DL_LABELS=[
 ['ModernTCN_SE_Attn','ModernTCN-SE'],
 ['CfC_ContinuousRNN','CfC Liquid (Δt)'],
 ['TinyPatchConformer','PatchConformer'],
 ['CSI_MAE_Classifier','CSI-MAE (SSL)'],
 ['DeepSVDD_VAE_OOD','DeepSVDD-VAE'],
];
export default function RecognitionPanel({live}){
 const trusted=['EMPTY','OCCUPIED'].includes(live.state);
 const current=live.current_state==='OCCUPIED'?'CÓ NGƯỜI':live.current_state==='EMPTY'?'KHÔNG CÓ NGƯỜI':'—';
 const stableProbability=trusted?(live.stable_state==='EMPTY'?live.p_empty:live.p_occupied):null;
 const oodText=(live.ood_status??'NOT_CHECKED')+(Number.isFinite(live.ood_score)?` (${live.ood_score.toFixed(2)})`:'');
 return <aside className={'recognition-panel '+(live.state==='OCCUPIED'?'warm':'')+(live.state==='OOD'?' warning':'')} data-testid="realtime-panel">
  <div className="result-heading"><h2>NHẬN DIỆN DEEP LEARNING</h2><span className={'demo-live '+(live.node_status!=='ONLINE'?'paused':'')}><i key={live.sequence}/>CSI {live.node_status==='ONLINE'?'LIVE':'OFFLINE'}</span></div>
  <div className="live-update" data-testid="live-update"><span key={live.sequence} className="update-dot"/>Window #{live.sequence??0} · {live.timestamp?new Date(live.timestamp).toLocaleTimeString('vi-VN'):'Chưa có window'}<small>Mỗi 3 giây · Packet gần nhất: {Number.isFinite(live.last_packet_age_s)?live.last_packet_age_s.toFixed(1)+'s':'—'}</small></div>
  <div className="result-state" aria-live="polite"><h3 data-testid="live-state">{live.display_state}</h3><span>{trusted?'Trạng thái ổn định · Nhãn: '+(live.stable_state==='OCCUPIED'?1:0):live.feature_status==='INSUFFICIENT_PACKETS'?'CHẤT LƯỢNG CSI THẤP':'Đang chờ kết quả đủ điều kiện'}</span></div>
  <div className="confidence-block"><span>Xác suất của trạng thái ổn định</span><strong data-testid="confidence">{percent(stableProbability)}</strong></div>
  <div className="current-prediction"><span>Dự đoán cửa sổ hiện tại</span><b data-testid="current-prediction">{current} {percent(live.confidence)}</b>{live.state==='OOD'?<small>Chỉ để chẩn đoán — không coi là kết quả đáng tin.</small>:null}</div>
  {['p_empty','p_occupied'].map((key,i)=><div className="probability" key={key}><span>{i?'CÓ NGƯỜI':'KHÔNG CÓ NGƯỜI'} <b data-testid={key}>{percent(live[key])}</b></span><div className="confidence-meter"><div style={{width:(Number.isFinite(live[key])?live[key]*100:0)+'%'}}/></div></div>)}
  <div className="metric-cards">
   <div><span>Node</span><b>Node 1 · {live.node_status}</b></div>
   <div><span>Packet CSI / 3 giây</span><b data-testid="packet-count">{live.packet_count_384??0}</b></div>
   <div><span>Tốc độ CSI 384B</span><b>{Number(live.packet_rate??0).toFixed(2)} packet/s</b></div>
   <div><span>Engine</span><b data-testid="model-name">{live.model??'5-DL Ensemble · ONNX'}</b></div>
   <div><span>OOD (DeepSVDD)</span><b>{oodText}</b></div>
   <div><span>Feature</span><b>{live.feature_status??'WAITING'}</b></div>
  </div>
  {live.dl_votes?<div className="live-features" data-testid="dl-votes"><b>5 mô hình Deep Learning · P(Có người)</b>{DL_LABELS.filter(([k])=>Number.isFinite(live.dl_votes[k])).map(([key,label])=><div key={key}><span>{label}</span><strong>{percent(live.dl_votes[key])}</strong></div>)}</div>:null}
  <div className="live-features"><b>CSI của cửa sổ hiện tại</b>{[['temporal_motion_energy','Motion energy'],['mean_temporal_std','Temporal STD'],['temporal_rms_difference','RMS difference'],['csi_mean_amplitude','Mean amplitude']].map(([key,label])=><div key={key}><span>{label}</span><strong data-testid={'feature-'+key}>{Number.isFinite(live.features?.[key])?live.features[key].toFixed(3):'—'}</strong></div>)}</div>
  <p className="update-note">30 packet / 3 giây là bình thường ở traffic 10 Hz. Xác suất tổng hợp từ 5 mạng Deep Learning chạy thời gian thực qua ONNX Runtime.</p>
  <p className="confidence-disclaimer">Realtime experimental demo - trạng thái EMPTY chưa được xác nhận độc lập trong môi trường hiện tại.</p>
  <p className="reference-limit">Xác suất từ tổ hợp Deep Learning thật, không phải độ chính xác giả lập. Nhận diện dùng Node 1; Node 2 chưa kết nối.</p>
  {live.detail?<p role="alert">{live.detail}</p>:null}
 </aside>;
}