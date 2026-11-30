import { defineConfig } from "@playwright/test";
const port=Number(process.env.WAREHOUSE_TEST_PORT || 18067);
const python=process.env.WAREHOUSE_PYTHON || "python";
export default defineConfig({
  testDir:"./tests",workers:1, timeout:30000,
  use:{baseURL:`http://127.0.0.1:${port}`,viewport:{width:1400,height:960},
    launchOptions:{executablePath:process.env.WAREHOUSE_BROWSER || undefined}},
  webServer:{command:`"${python}" -m warehouse.service --port ${port}`,cwd:"..",
    url:`http://127.0.0.1:${port}/`,reuseExistingServer:false,timeout:30000}
});
