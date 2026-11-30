import { expect, test } from "@playwright/test";

test("inspect and play a matched workload",async({page})=>{
  const errors:string[]=[];
  page.on("pageerror",e=>errors.push(e.message));
  await page.goto("/");
  const policy=page.getByRole("article",{name:"Policy + recovery",exact:true});
  const planner=page.getByRole("article",{name:"Reservation planner",exact:true});
  await expect(policy).toBeVisible();
  await expect(planner).toBeVisible();
  await page.getByRole("button",{name:"Advance one tick"}).click();
  await expect(page.getByTestId("current-tick")).toHaveText("1");
  await page.getByRole("button",{name:"Inspect robot 3 in Policy + recovery",exact:true}).click();
  await expect(page.getByRole("combobox",{name:"Inspect robot",exact:true})).toHaveValue("2");
  await page.getByLabel("Playback speed").selectOption("4");
  await page.getByRole("button",{name:"Play",exact:false}).first().click();
  await expect.poll(async()=>Number(await page.getByTestId("current-tick").innerText())).toBeGreaterThan(2);
  await page.getByRole("button",{name:"Pause",exact:false}).click();
  await page.getByLabel("Replay tick").focus();
  await page.keyboard.press("End");
  await expect(page.getByRole("button",{name:"Advance one tick"})).toBeDisabled();
  await page.getByRole("button",{name:"Play",exact:false}).first().click();
  await expect.poll(async()=>Number(await page.getByTestId("current-tick").innerText())).toBeLessThan(30);
  expect(errors).toEqual([]);
});

test("load a closure and inspect a robot during its outage",async({page})=>{
  await page.goto("/");
  await page.getByRole("combobox",{name:"Warehouse",exact:true}).selectOption("crossdock");
  await page.getByLabel("Robot 1 outage",{exact:false}).check();
  await page.getByLabel("Close one aisle cell").check();
  await page.getByLabel("Workload seed").fill("1092");
  await page.getByRole("button",{name:"Load scenario"}).click();
  await expect(page.locator(".closure")).toHaveCount(2);
  const scrub=page.getByLabel("Replay tick");
  await scrub.press("Home");
  for(let i=0;i<55;i++) await scrub.press("ArrowRight");
  await expect(page.locator(".phase",{hasText:"Offline"})).toHaveCount(2);
  if(process.env.WAREHOUSE_PREVIEW) await page.screenshot({path:process.env.WAREHOUSE_PREVIEW,fullPage:true});
  await page.getByRole("combobox",{name:"Compare with planner",exact:true}).selectOption("actor");
  await page.getByRole("combobox",{name:"Traffic",exact:true}).selectOption("quiet");
  await page.getByRole("button",{name:"Load scenario"}).click();
  await expect(page.getByRole("article",{name:"Local policy",exact:true})).toBeVisible();
  await expect(page.getByRole("combobox",{name:"Inspect robot",exact:true}).locator("option")).toHaveCount(2);
});

test("mobile viewport keeps playback and both boards accessible",async({page})=>{
  await page.setViewportSize({width:390,height:844});
  await page.goto("/");
  await expect(page.locator(".map")).toHaveCount(2);
  expect(await page.evaluate(()=>document.documentElement.scrollWidth <= innerWidth)).toBeTruthy();
  const scrub=page.getByLabel("Replay tick");
  await scrub.press("Home");
  for(let i=0;i<19;i++) await scrub.press("ArrowRight");
  await expect(page.getByTestId("current-tick")).toHaveText("19");
  await page.getByRole("button",{name:"Inspect robot 2 in Reservation planner",exact:true}).click();
  await expect(page.getByRole("combobox",{name:"Inspect robot",exact:true})).toHaveValue("1");
  if(process.env.WAREHOUSE_MOBILE_PREVIEW) await page.screenshot({path:process.env.WAREHOUSE_MOBILE_PREVIEW,fullPage:true});
});
