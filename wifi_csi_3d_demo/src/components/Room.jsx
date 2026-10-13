function Box({position, size, color, ...rest}) {
  return <mesh position={position} castShadow receiveShadow {...rest}><boxGeometry args={size}/><meshStandardMaterial color={color} roughness={.8}/></mesh>;
}
export default function Room() {
  return <group>
    <Box position={[0,-.14,0]} size={[8.4,.24,6.5]} color="#263847"/>
    <mesh rotation={[-Math.PI/2,0,0]} position={[0,-.012,0]} receiveShadow>
      <planeGeometry args={[8,6]}/><meshStandardMaterial color="#344754" roughness={.95}/>
    </mesh>
    <gridHelper scale={[1,1,.75]} args={[8,16,'#718694','#4b606b']} position={[0,.003,0]}/>
    <Box position={[0,.85,-3.12]} size={[8.4,1.8,.15]} color="#425460"/>
    <Box position={[-4.12,.85,0]} size={[.15,1.8,6.3]} color="#425460"/>
    <Box position={[4.12,.42,0]} size={[.15,.95,6.3]} color="#374b59"/>
    <Box position={[0,.06,-3]} size={[8.1,.08,.055]} color="#a4b7be"/>
    <Box position={[-4,.06,0]} size={[.055,.08,6]} color="#a4b7be"/>
    <group position={[-.9,0,-1.8]}>
      <Box position={[0,.85,0]} size={[1.65,.12,.85]} color="#a98b69"/>
      {[-.65,.65].flatMap(x=>[-.3,.3].map(z=><Box key={x+','+z} position={[x,.4,z]} size={[.075,.8,.075]} color="#26333d"/>))}
    </group>
    <group position={[-1.15,0,-.75]}>
      <Box position={[0,.47,0]} size={[.6,.1,.58]} color="#627781"/>
      <Box position={[0,.84,.25]} size={[.6,.7,.075]} color="#627781"/>
      {[-.23,.23].flatMap(x=>[-.22,.22].map(z=><Box key={x+','+z} position={[x,.22,z]} size={[.055,.44,.055]} color="#293c48"/>))}
    </group>
    {[[-3.15,0,-1.75],[3.05,0,-1.5],[2.65,0,2.1]].map((p,i)=><group position={p} key={i}>
      <Box position={[0,.4,0]} size={[.08,.8,.08]} color="#6a7e89"/>
      <Box position={[0,.02,0]} size={[.48,.04,.45]} color="#2a3947"/>
      <Box position={[0,.82,0]} size={[.65,.07,.5]} color="#536975"/>
    </group>)}
  </group>;
}
