import {useRef,useState} from 'react';
import Scene from './components/Scene';
import Controls from './components/Controls';
import RecognitionPanel from './components/RecognitionPanel';
import useLive from './useLive';
export default function App(){
 const live=useLive();
 const occupied=live.state==='OCCUPIED'&&live.stable_state==='OCCUPIED';
 const personUncertain=live.state==='OOD'&&live.prediction===1&&live.feature_status==='OK'&&live.node_status==='ONLINE';
 const personVisible=occupied||personUncertain;
 const [playing,setPlaying]=useState(true),[preset,setPreset]=useState('perspective'),[resetKey,setResetKey]=useState(0);
 const time=useRef(0);
 const reset=()=>{setPreset('perspective');setResetKey(k=>k+1)};
 return <main className="app">
  <header><div className="brand"><span className="brand-symbol">◉</span> CSI / LIVE</div><span className="header-caption">ESP32-S3 · NODE 1 LIVE</span></header>
  <section className="intro"><p className="eyebrow">QUAN SÁT MÔI TRƯỜNG QUA TÍN HIỆU</p><h1>Phát hiện người <span>bằng sóng Wi-Fi.</span></h1></section>
  <div className="demo-layout"><section className="scene-panel" aria-label="Phòng Wi-Fi 3D">
   <div className="scene-topbar"><span>KHÔNG GIAN QUAN SÁT</span><span className={'state-pill '+(occupied?'warm':'')}>{live.display_state}</span></div>
   <Scene {...{occupied,playing,time,resetKey}} personVisible={personVisible} personUncertain={personUncertain} nodeOnline={live.node_status==='ONLINE'} updateKey={live.sequence} cameraPreset={preset}/>
   <div className="scene-hint">Kéo để xoay · Cuộn để phóng to / thu nhỏ</div>
   <Controls {...{playing,setPlaying,preset,setPreset}} onReset={reset}/>
  </section><RecognitionPanel live={live}/></div>
  <section className="simple-principle"><b>NGUYÊN LÝ</b><p>Router phát Wi-Fi → ESP32-S3 Node 1 thu CSI 384B → Cửa sổ 3 giây (4 kênh I/Q + pha liên hợp khử CFO/SFO) → Tổ hợp 5 mô hình Deep Learning (ONNX) → Nhận diện & lọc nhiễu OOD thời gian thực.</p></section>
  <footer>Mô hình minh họa nguyên lý Wi-Fi CSI, không phải mô phỏng vật lý sóng RF chính xác.</footer>
 </main>;
}