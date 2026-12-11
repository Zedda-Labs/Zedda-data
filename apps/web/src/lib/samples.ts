// Deterministic realistic sample datasets (150 rows each) for interactive AutoSage workflows

function createRng(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function generateTitanicCsv(): string {
  const rand = createRng(42);
  const firstNamesMale = ["Owen", "William", "James", "Timothy", "Anders", "Charles", "Joseph", "Lawrence", "George", "Henry"];
  const firstNamesFemale = ["Laina", "Elizabeth", "Marguerite", "Hulda", "Mary", "Anna", "Torborg", "Ellen", "Clara", "Alice"];
  const lastNames = ["Braund", "Cumings", "Heikkinen", "Futrelle", "Allen", "Moran", "McCarthy", "Sandstrom", "Bonnell", "Saundercock"];
  const embarkedList = ["S", "C", "Q"];

  const lines = ["passenger_id,survived,pclass,name,sex,age,sibsp,parch,ticket,fare,cabin,embarked"];
  for (let i = 1; i <= 150; i++) {
    const sex = rand() < 0.42 ? "female" : "male";
    const rClass = rand();
    const pclass = rClass < 0.25 ? 1 : rClass < 0.52 ? 2 : 3;
    const baseAge = 16 + rand() * 44;
    const ageMissing = rand() < 0.08;
    const age = ageMissing ? "" : Math.round(baseAge + (pclass === 1 ? 8 : pclass === 3 ? -4 : 0)).toString();
    const sibsp = rand() < 0.7 ? 0 : rand() < 0.85 ? 1 : 2;
    const parch = rand() < 0.78 ? 0 : 1;
    const baseFare = pclass === 1 ? 45 + rand() * 90 : pclass === 2 ? 15 + rand() * 25 : 7 + rand() * 14;
    const fare = baseFare.toFixed(2);
    const embarked = pclass === 1 && rand() < 0.4 ? "C" : embarkedList[Math.floor(rand() * embarkedList.length)];
    const cabin = pclass === 1 && rand() < 0.7 ? `C${10 + (i % 90)}` : "";

    let survProb = 0.2;
    if (sex === "female") survProb += 0.45;
    if (pclass === 1) survProb += 0.22;
    else if (pclass === 2) survProb += 0.08;
    if (!ageMissing && Number(age) < 16) survProb += 0.15;
    const survived = rand() < Math.min(0.95, survProb) ? 1 : 0;

    const first = sex === "female" ? firstNamesFemale[i % firstNamesFemale.length] : firstNamesMale[i % firstNamesMale.length];
    const last = lastNames[(i * 3) % lastNames.length];
    const title = sex === "female" ? "Miss." : "Mr.";
    const name = `"${last}, ${title} ${first}"`;
    const ticket = `TK-${10000 + i * 17}`;
    lines.push(`${i},${survived},${pclass},${name},${sex},${age},${sibsp},${parch},${ticket},${fare},${cabin},${embarked}`);
  }
  return lines.join("\n");
}

function generateHousingCsv(): string {
  const rand = createRng(1337);
  const zipcodes = [98178, 98125, 98028, 98136, 98074, 98053, 98003, 98115];
  const startDate = new Date("2024-01-05T00:00:00Z").getTime();

  const lines = [
    "id,sale_date,price,bedrooms,bathrooms,sqft_living,sqft_lot,floors,waterfront,view,condition,grade,yr_built,zipcode,lat,long",
  ];
  for (let i = 1; i <= 150; i++) {
    const saleDate = new Date(startDate + i * 2 * 86400000).toISOString().slice(0, 10);
    const bedrooms = 2 + Math.floor(rand() * 4);
    const bathrooms = Number((1 + Math.floor(rand() * 6) * 0.5).toFixed(1));
    const sqftLiving = Math.round(850 + bedrooms * 320 + rand() * 1400);
    const sqftLot = Math.round(sqftLiving * (2.2 + rand() * 3.5));
    const floors = rand() < 0.5 ? 1.0 : rand() < 0.85 ? 2.0 : 2.5;
    const waterfront = rand() < 0.08 ? 1 : 0;
    const view = waterfront ? 3 + Math.floor(rand() * 2) : Math.floor(rand() * 3);
    const condition = 2 + Math.floor(rand() * 4);
    const grade = Math.min(12, Math.max(5, Math.round(5 + sqftLiving / 600 + rand() * 2)));
    const yrBuilt = 1945 + Math.floor(rand() * 78);
    const zipcode = zipcodes[i % zipcodes.length];
    const lat = (47.32 + rand() * 0.42).toFixed(4);
    const lon = (-122.4 + rand() * 0.38).toFixed(4);

    const priceVal = Math.round(
      95000 +
      sqftLiving * 215 +
      bedrooms * 18000 +
      bathrooms * 24000 +
      grade * 26000 +
      waterfront * 280000 +
      (rand() - 0.5) * 45000
    );

    const lotStr = rand() < 0.04 ? "" : String(sqftLot);
    lines.push(
      `${i},${saleDate},${priceVal}.0,${bedrooms},${bathrooms},${sqftLiving},${lotStr},${floors},${waterfront},${view},${condition},${grade},${yrBuilt},${zipcode},${lat},${lon}`
    );
  }
  return lines.join("\n");
}

function generateChurnCsv(): string {
  const rand = createRng(9001);
  const contracts = ["Month-to-month", "One year", "Two year"];
  const payments = ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"];
  const internetOpts = ["Fiber optic", "DSL", "No"];
  const startDate = new Date("2023-06-01T00:00:00Z").getTime();

  const lines = [
    "customer_id,signup_date,churn,age,tenure,monthly_charges,total_charges,contract,payment_method,internet_service,gender,senior_citizen,partner,tech_support,paperless_billing",
  ];
  for (let i = 1; i <= 150; i++) {
    const signupDate = new Date(startDate + i * 3 * 86400000).toISOString().slice(0, 10);
    const contract = contracts[Math.floor(rand() * contracts.length)];
    const tenure = contract === "Two year" ? 24 + Math.floor(rand() * 48) : contract === "One year" ? 12 + Math.floor(rand() * 28) : 1 + Math.floor(rand() * 22);
    const internet = internetOpts[Math.floor(rand() * internetOpts.length)];
    const monthly = Number((internet === "Fiber optic" ? 72 + rand() * 35 : internet === "DSL" ? 45 + rand() * 25 : 20 + rand() * 15).toFixed(2));
    const totalCharges = rand() < 0.05 ? "" : (monthly * tenure * (0.95 + rand() * 0.1)).toFixed(2);
    const payment = contract === "Month-to-month" && rand() < 0.6 ? "Electronic check" : payments[Math.floor(rand() * payments.length)];
    const age = 22 + Math.floor(rand() * 48);
    const gender = rand() < 0.5 ? "Female" : "Male";
    const senior = age >= 60 ? 1 : 0;
    const partner = rand() < 0.52 ? "Yes" : "No";
    const techSupport = internet === "No" ? "No" : rand() < 0.45 ? "Yes" : "No";
    const paperless = rand() < 0.68 ? "Yes" : "No";

    let churnProb = 0.1;
    if (contract === "Month-to-month") churnProb += 0.35;
    if (tenure < 10) churnProb += 0.25;
    if (internet === "Fiber optic") churnProb += 0.14;
    if (payment === "Electronic check") churnProb += 0.12;
    if (techSupport === "Yes") churnProb -= 0.14;
    const churn = rand() < Math.max(0.03, Math.min(0.92, churnProb)) ? 1 : 0;

    lines.push(
      `${i},${signupDate},${churn},${age},${tenure},${monthly},${totalCharges},${contract},${payment},${internet},${gender},${senior},${partner},${techSupport},${paperless}`
    );
  }
  return lines.join("\n");
}

export function getSampleCsv(name: "titanic" | "housing" | "churn"): string {
  if (name === "titanic") return generateTitanicCsv();
  if (name === "housing") return generateHousingCsv();
  return generateChurnCsv();
}
