import { useRef } from 'react';
import { Html } from '@react-three/drei';
import { useFrame, useThree } from '@react-three/fiber';
import { ROUTER } from '../data/simulation';
export default function Router({time}) {
  const waves=useRef([]);const {gl}=useThree();
  useFrame(()=>{
    waves.current.forEach((wave,i)=>{
      const phase=(time.current*.22+i/3)%1;
      wave.scale.setScalar(.3+phase*1.25);
      wave.material.opacity=.5*(1-phase);
    });
    if(waves.current[0]) gl.domElement.dataset.routerPulse=waves.current[0].scale.x.toFixed(4);
  });
  return <group position={ROUTER}>
    <mesh castShadow><boxGeometry args={[.65,.19,.43]}/><meshStandardMaterial color="#d9e0de" roughness={.4}/></mesh>
    {[-.22,.22].map(x=><mesh key={x} position={[x,.23,-.09]} rotation={[0,0,x*.5]}><cylinderGeometry args={[.018,.026,.45,8]}/><meshStandardMaterial color="#99b3bc"/></mesh>)}
    <mesh position={[0,0,.22]}><sphereGeometry args={[.024,8,8]}/><meshBasicMaterial color="#a8e1c8"/></mesh>
    {[0,1,2].map(i=><mesh key={i} name={'router-wave-'+i} ref={el=>waves.current[i]=el} rotation={[-Math.PI/2,0,0]} position={[0,-.15,0]}>
      <ringGeometry args={[.975,1,80]}/><meshBasicMaterial color="#8bc7cf" transparent depthWrite={false} opacity={.25}/>
    </mesh>)}
    <Html center position={[0,.86,0]}><div className="scene-label router-label">BỘ PHÁT WI-FI<span>Phát tín hiệu Wi-Fi</span></div></Html>
  </group>;
}
