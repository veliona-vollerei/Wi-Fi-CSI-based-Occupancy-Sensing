import {test,expect} from '@playwright/test';
import fs from 'node:fs';
const base={app:'wifi-csi-node1-live',sequence:1,node_id:1,node_status:'ONLINE',packet_count_384:30,packet_rate:10,feature_status:'OK',ood_status:'IN_RANGE',prediction:1,current_state:'OCCUPIED',p_empty:.06,p_occupied:.94,confidence:.94,stable_state:'OCCUPIED',state:'OCCUPIED',display_state:'CÓ NGƯỜI'};
test('live states, actual probability values, fail safe and camera',async({page})=>{
 let channel;const errors=[];page.on('pageerror',e=>errors.push(e.message));
 await page.routeWebSocket('ws://127.0.0.1:8765/ws',ws=>{channel=ws});
 await page.goto('/');await expect(page.getByTestId('scene')).toHaveAttribute('data-ready','true');
 await expect(page.getByTestId('live-state')).toHaveText('MẤT TÍN HIỆU');
 await expect(page.locator('.person-label')).toHaveCount(0);
 const send=data=>channel.send(JSON.stringify({...base,...data}));
 send({state:'CALIBRATING',display_state:'ĐANG THU TÍN HIỆU',stable_state:null,prediction:null,confidence:null,p_empty:null,p_occupied:null,feature_status:'CALIBRATING'});
 await expect(page.getByTestId('live-state')).toHaveText('ĐANG THU TÍN HIỆU');
 await expect(page.getByTestId('confidence')).toHaveText('—');
 send({sequence:42,timestamp:'2026-10-13T14:00:00Z',features:{temporal_motion_energy:2.123}});await expect(page.locator('.person-label')).toHaveCount(1);
 await expect(page.getByTestId('live-update')).toContainText('Window #42');await expect(page.getByTestId('feature-temporal_motion_energy')).toHaveText('2.123');
 await expect(page.getByTestId('confidence')).toHaveText('94,0%');
 await expect(page.getByTestId('p_empty')).toHaveText('6,0%');
 await expect(page.getByTestId('packet-count')).toHaveText('30');
 await expect(page.locator('.node-label').filter({hasText:'Node 2'})).toContainText('chưa kết nối');
 await expect(page.getByRole('button',{name:/^EMPTY|^OCCUPIED/})).toHaveCount(0);
 send({state:'EMPTY',stable_state:'EMPTY',display_state:'KHÔNG CÓ NGƯỜI',prediction:0,current_state:'EMPTY',p_empty:.87,p_occupied:.13,confidence:.87});
 await expect(page.locator('.person-label')).toHaveCount(0);await expect(page.getByTestId('confidence')).toHaveText('87,0%');
 send({state:'OOD',display_state:'TÍN HIỆU NGOÀI PHÂN BỐ',ood_status:'OUT OF DISTRIBUTION',stable_state:null});
 await expect(page.getByTestId('live-state')).toHaveText('TÍN HIỆU NGOÀI PHÂN BỐ');await expect(page.getByTestId('confidence')).toHaveText('—');
 await expect(page.locator('.person-label')).toHaveCount(1);await expect(page.locator('.person-label')).toContainText('OOD · Chưa xác nhận');
 send({state:'CALIBRATING',display_state:'ĐANG THU TÍN HIỆU',feature_status:'INSUFFICIENT_PACKETS',packet_count_384:10,prediction:null,stable_state:null,p_empty:null,p_occupied:null,confidence:null});
 await expect(page.getByText('CHẤT LƯỢNG CSI THẤP',{exact:true})).toBeVisible();
 for(const state of ['MODEL_ERROR','TRAFFIC_ERROR']){
  send({state,display_state:state.replace('_',' '),confidence:null,stable_state:null});
  await expect(page.getByTestId('live-state')).toHaveText(state.replace('_',' '));
 }
 send({});
 // No updates: stale occupied must disappear within six seconds (+ browser scheduling tolerance).
 await expect(page.getByTestId('live-state')).toHaveText('MẤT TÍN HIỆU',{timeout:6800});
 await expect(page.locator('.person-label')).toHaveCount(0);await expect(page.getByTestId('confidence')).toHaveText('—');
 const canvas=page.locator('canvas');
 await page.getByRole('button',{name:'NHÌN TỪ TRÊN',exact:true}).click();
 await expect.poll(()=>canvas.getAttribute('data-camera-position')).toBe('0.000,13.000,0.010');
 await page.getByRole('button',{name:'GÓC PHỐI CẢNH',exact:true}).click();
 const before=await canvas.getAttribute('data-camera-position'),b=await canvas.boundingBox();
 await page.mouse.move(b.x+b.width*.5,b.y+b.height*.6);await page.mouse.down();await page.mouse.move(b.x+b.width*.6,b.y+b.height*.7,{steps:10});await page.mouse.up();
 await expect.poll(()=>canvas.getAttribute('data-camera-position')).not.toBe(before);
 const rotated=await canvas.getAttribute('data-camera-position');await page.mouse.wheel(0,-180);
 await expect.poll(()=>canvas.getAttribute('data-camera-position')).not.toBe(rotated);
 await page.getByRole('button',{name:/ĐẶT LẠI/}).click();
 await expect.poll(()=>canvas.getAttribute('data-camera-position')).toBe('7.000,8.000,9.000');
 expect(errors).toEqual([]);
 for(const file of ['src/App.jsx','src/components/RecognitionPanel.jsx','src/useLive.js']){
  expect(fs.readFileSync(file,'utf8')).not.toMatch(/Math\.random|demoConfidence|97,08|94\.3/);
 }
});
test('responsive canvas fills viewport',async({page})=>{
 await page.routeWebSocket('ws://127.0.0.1:8765/ws',ws=>{ws.send(JSON.stringify(base))});
 for(const [width,height] of [[1680,850],[390,844]]){
  await page.setViewportSize({width,height});await page.goto('/');
  await expect(page.getByTestId('scene')).toHaveAttribute('data-ready','true');
  await expect.poll(()=>page.getByTestId('scene').evaluate(e=>Math.abs(e.getBoundingClientRect().height-e.querySelector('canvas').getBoundingClientRect().height))).toBeLessThan(2);
  expect(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth)).toBe(true);
  await page.screenshot({path:'test-results/live-layout-'+width+'.png',fullPage:true});
 }
});
