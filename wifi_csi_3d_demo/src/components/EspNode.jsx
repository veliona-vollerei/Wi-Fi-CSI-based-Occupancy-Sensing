import {useRef,useEffect} from 'react';
import {Html} from '@react-three/drei';
import {useFrame} from '@react-three/fiber';
import {NODES} from '../data/simulation';
export default function EspNode({id,online,updateKey}){
 const glow=useRef(),received=useRef(0);
 const live=id===1&&online;
 useEffect(()=>{received.current=performance.now()},[updateKey]);
 useFrame(()=>{if(glow.current){
  const pulse=live?Math.max(0,1-(performance.now()-received.current)/1500):0;
  glow.current.scale.setScalar(1+pulse*.25);glow.current.material.opacity=live?.15+pulse*.6:.06;
 }});
 return <group position={NODES[id]}>
 <mesh castShadow><boxGeometry args={[.4,.16,.57]}/><meshStandardMaterial color={live?'#72adb5':'#647078'} roughness={.5}/></mesh>
 <mesh position={[0,.09,0]}><boxGeometry args={[.2,.055,.22]}/><meshStandardMaterial color="#1e2b34" metalness={.7} roughness={.3}/></mesh>
 <mesh ref={glow} position={[0,-.15,0]} rotation={[-Math.PI/2,0,0]}><ringGeometry args={[.35,.39,48]}/><meshBasicMaterial color={live?'#78c8d0':'#737d83'} transparent depthWrite={false}/></mesh>
 <Html center position={[0,.75,0]}><div className="scene-label node-label" style={{borderColor:live?'#85bec5':'#737d83',color:live?'#a9e0e5':'#9ca5ab'}}>Node {id} - {id===2?'chưa kết nối':live?'LIVE':'OFFLINE'}<span>ESP32-S3 · {id===2?'Minh họa':'Thu CSI'}</span></div></Html>
 </group>;
}