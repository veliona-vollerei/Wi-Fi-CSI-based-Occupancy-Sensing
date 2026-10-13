export default function Controls({playing,setPlaying,preset,setPreset,onReset}){
 return <div className="controls"><span className="live-control-note">Trạng thái do Node 1 cập nhật · Tạm dừng chỉ áp dụng hoạt cảnh</span><div className="view-controls">
 <button onClick={()=>setPlaying(!playing)} aria-label={playing?'Tạm dừng':'Tiếp tục'}>{playing?'Ⅱ TẠM DỪNG':'▶ TIẾP TỤC'}</button>
 <button onClick={onReset}>↺ ĐẶT LẠI GÓC NHÌN</button>
 <button onClick={()=>setPreset('top')} aria-pressed={preset==='top'}>NHÌN TỪ TRÊN</button>
 <button onClick={()=>setPreset('perspective')} aria-pressed={preset==='perspective'}>GÓC PHỐI CẢNH</button>
 </div></div>;
}