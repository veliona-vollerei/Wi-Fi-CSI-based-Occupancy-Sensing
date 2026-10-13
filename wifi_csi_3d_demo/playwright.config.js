import { defineConfig } from '@playwright/test';
export default defineConfig({
  testDir: './tests', testMatch: '**/*.spec.js', timeout: 60000, workers: 1, retries: 0,
  reporter: [['list'],['html',{open:'never'}]],
  use: { baseURL:'http://127.0.0.1:5174', viewport:{width:1366,height:768},
    channel:'msedge', headless:true,
    launchOptions:{args:['--use-angle=swiftshader','--enable-unsafe-swiftshader']},
    screenshot:'only-on-failure', trace:'retain-on-failure' },
  webServer:{command:'npm run dev -- --port 5174 --strictPort',url:'http://127.0.0.1:5174',reuseExistingServer:true,timeout:60000},
});
