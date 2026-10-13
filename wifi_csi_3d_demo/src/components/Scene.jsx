import { Suspense, useEffect, useRef, useState, Component } from 'react';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';
import { CAMERAS } from '../data/simulation';
import Room from './Room';import Router from './Router';import EspNode from './EspNode';import Person from './Person';
class SceneError extends Component {
  state={error:false};
  static getDerivedStateFromError(){return {error:true}}
  render(){return this.state.error?<div className="webgl-fallback">Không khởi tạo được 3D. Hãy bật tăng tốc đồ họa trong trình duyệt và tải lại trang.</div>:this.props.children}
}
function World({occupied,playing,time,cameraPreset,resetKey,onReady,nodeOnline,updateKey,personVisible,personUncertain}) {
  const controls=useRef();
  const {camera,gl}=useThree();
  useEffect(()=>{onReady(true)},[onReady]);
  useEffect(()=>{
    const p=CAMERAS[cameraPreset];
    const orbit=controls.current;
    if(orbit){orbit.enableDamping=false;orbit.update()}
    camera.position.set(...p.position);camera.lookAt(...p.target);
    if(orbit){orbit.target.set(...p.target);orbit.update();orbit.enableDamping=true}
  },[camera,cameraPreset,resetKey]);
  useFrame((_,delta)=>{if(playing) time.current+=Math.min(delta,.05)});
  useEffect(()=>{
    const changed=()=>{
      const changedPosition=camera.position.toArray().map(x=>x.toFixed(3)).join(',');
      gl.domElement.dataset.cameraPosition=changedPosition;
    };
    controls.current?.addEventListener('change',changed);changed();
    return ()=>controls.current?.removeEventListener('change',changed);
  },[camera,gl]);
  return <>
    <ambientLight intensity={1.4}/><hemisphereLight args={['#d9edff','#19212b',1.1]}/>
    <directionalLight position={[3,9,4]} intensity={2.2} castShadow shadow-mapSize={[1024,1024]} shadow-camera-left={-6} shadow-camera-right={6} shadow-camera-top={6} shadow-camera-bottom={-6} shadow-bias={-.001}/>
    <Room/><Router time={time}/>
    {[1,2].map(id=><EspNode key={id} id={id} online={nodeOnline} updateKey={updateKey}/>)}
    {(personVisible??occupied)&&<Person time={time} uncertain={personUncertain}/>}
    <OrbitControls ref={controls} makeDefault enableDamping dampingFactor={.07} minDistance={5} maxDistance={23} maxPolarAngle={Math.PI/2-.035}/>
  </>;
}
export default function Scene(props) {
  const [ready,setReady]=useState(false);
  return <div className="canvas-wrap" data-testid="scene" data-ready={ready} data-state={props.occupied?'OCCUPIED':'EMPTY'}>
    <SceneError><Canvas style={{ position: 'absolute', inset: 0 }} shadows dpr={[1,1.6]} camera={{position:CAMERAS.perspective.position,fov:42}} gl={{antialias:true,alpha:true}} fallback={<div className="webgl-fallback">Trình duyệt cần hỗ trợ WebGL để hiển thị scene 3D.</div>}>
      <Suspense fallback={null}><World {...props} onReady={setReady}/></Suspense>
    </Canvas></SceneError>
  </div>;
}
