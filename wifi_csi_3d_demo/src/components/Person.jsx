import { useRef } from 'react';
import { useFrame } from '@react-three/fiber';
import { Html } from '@react-three/drei';
import { PERSON } from '../data/simulation';
export default function Person({time,uncertain=false}) {
  const body=useRef(),ring=useRef();
  useFrame(()=>{
    if(body.current) body.current.rotation.z=Math.sin(time.current*.8)*.025;
    if(ring.current){const f=(time.current*.35)%1;ring.current.scale.setScalar(.65+f*.7);ring.current.material.opacity=.38*(1-f);}
  });
  return <group position={PERSON}>
    <group ref={body}>
      <mesh position={[0,1.65,0]} castShadow><sphereGeometry args={[.17,20,20]}/><meshStandardMaterial transparent={uncertain} opacity={uncertain?.45:1} color="#f2b782"/></mesh>
      <mesh position={[0,1.15,0]} castShadow><capsuleGeometry args={[.23,.48,8,16]}/><meshStandardMaterial transparent={uncertain} opacity={uncertain?.45:1} color="#d79158" roughness={.8}/></mesh>
      {[-1,1].map(s=><group key={s}>
        <mesh position={[s*.13,.48,0]} castShadow><capsuleGeometry args={[.095,.65,6,12]}/><meshStandardMaterial transparent={uncertain} opacity={uncertain?.45:1} color="#a76b47"/></mesh>
        <mesh position={[s*.31,1.07,0]} rotation={[0,0,s*.12]} castShadow><capsuleGeometry args={[.075,.48,6,12]}/><meshStandardMaterial transparent={uncertain} opacity={uncertain?.45:1} color="#f2b782"/></mesh>
      </group>)}
    </group>
    <mesh ref={ring} rotation={[-Math.PI/2,0,0]} position={[0,.018,0]}><ringGeometry args={[.45,.48,64]}/><meshBasicMaterial color="#f2af70" transparent opacity={.3}/></mesh>
    <Html center position={[0,2.08,0]}><div className="scene-label person-label">{uncertain?'DỰ ĐOÁN CÓ NGƯỜI':'NGƯỜI'}<span>{uncertain?'OOD · Chưa xác nhận':'Trạng thái ổn định từ model'}</span></div></Html>
  </group>;
}
