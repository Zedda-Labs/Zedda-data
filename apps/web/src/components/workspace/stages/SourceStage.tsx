"use client";

import { useState, useRef, useCallback } from "react";
import { useAutoSage } from "@/lib/store";
import { Upload as UploadIcon, FileSpreadsheet as FileSpreadsheetIcon, FileJson as FileJsonIcon, FileText as FileTextIcon, Database as DatabaseIcon, Loader2 as Loader } from "lucide-react";
import { toast } from "sonner";

const SUPPORTED_FORMATS = [
  { ext: "csv", icon: FileTextIcon, label: "CSV", desc: "Comma-separated values" },
  { ext: "xlsx", icon: FileSpreadsheetIcon, label: "Excel", desc: "XLSX / XLS" },
  { ext: "parquet", icon: DatabaseIcon, label: "Parquet", desc: "Columnar format" },
  { ext: "json", icon: FileJsonIcon, label: "JSON", desc: "Structured records" },
];

export function SourceStage() {
  const { uploadDataset, currentProjectId } = useAutoSage();
  const [uploading, setUploading] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);

  const handleFile = useCallback(async (file: File) => {
    setUploading(true);
    const result = await uploadDataset(file);
    setUploading(false);
    if (result.success) {
      toast.success(`Loaded ${file.name}`);
    } else {
      toast.error(`Upload failed: ${result.error}`);
    }
  }, [uploadDataset]);

  const onDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setDragOver(false);
    const file = e.dataTransfer.files?.[0];
    if (file) handleFile(file);
  }, [handleFile]);

  return (
    <div className="max-w-3xl mx-auto py-8 space-y-6">
      <div>
        <h2 className="text-lg font-semibold">Connect your data source</h2>
        <p className="text-sm text-stone-500 mt-1">
          Upload a CSV, Excel, Parquet, or JSON dataset to start profiling and AutoML.
        </p>
      </div>

      {/* Dropzone */}
      <div
        onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
        onDragLeave={() => setDragOver(false)}
        onDrop={onDrop}
        onClick={() => !uploading && fileInput.current?.click()}
        className={`border-2 border-dashed rounded-lg p-12 text-center cursor-pointer transition ${
          dragOver ? "border-stone-900 bg-stone-50" : "border-stone-300 hover:border-stone-400"
        }`}
      >
        <input
          ref={fileInput}
          type="file"
          accept=".csv,.xlsx,.xls,.parquet,.json"
          className="hidden"
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) handleFile(file);
            e.target.value = "";
          }}
        />
        {uploading ? (
          <div className="space-y-2">
            <Loader className="w-8 h-8 mx-auto text-stone-400 animate-spin" />
            <p className="text-sm text-stone-600">Loading into Python runtime…</p>
            <p className="text-[11px] text-stone-400">Large files may take a moment</p>
          </div>
        ) : (
          <div className="space-y-2">
            <UploadIcon className="w-8 h-8 mx-auto text-stone-400" />
            <p className="text-sm text-stone-700">
              <span className="font-medium">Click to upload</span> or drag & drop
            </p>
            <p className="text-[11px] text-stone-400">CSV, Excel, Parquet, or JSON · up to ~50MB recommended</p>
          </div>
        )}
      </div>

      {/* Supported formats */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-2">
        {SUPPORTED_FORMATS.map(f => {
          const Icon = f.icon;
          return (
            <div key={f.ext} className="border border-stone-200 rounded-md p-3 text-center">
              <Icon className="w-4 h-4 mx-auto text-stone-500 mb-1.5" />
              <p className="text-xs font-medium">{f.label}</p>
              <p className="text-[10px] text-stone-400">{f.desc}</p>
            </div>
          );
        })}
      </div>

      {/* Sample datasets */}
      <div className="border border-stone-200 rounded-md p-4 space-y-2">
        <p className="text-xs font-medium text-stone-700">Don&apos;t have a dataset handy? Try a built-in sample:</p>
        <div className="flex flex-wrap gap-2">
          <SampleButton
            label="Titanic (classification)"
            onClick={() => loadSample("titanic", handleFile)}
          />
          <SampleButton
            label="Housing (regression)"
            onClick={() => loadSample("housing", handleFile)}
          />
          <SampleButton
            label="Customer Churn (classification)"
            onClick={() => loadSample("churn", handleFile)}
          />
        </div>
      </div>
    </div>
  );
}

function SampleButton({ label, onClick }: { label: string; onClick: () => void }) {
  return (
    <button
      onClick={onClick}
      className="text-xs px-2.5 py-1.5 border border-stone-300 rounded hover:bg-stone-100 text-stone-700"
    >
      {label}
    </button>
  );
}

async function loadSample(name: "titanic" | "housing" | "churn", handle: (file: File) => void) {
  let csv = "";
  if (name === "titanic") {
    csv = TITANIC_CSV;
  } else if (name === "housing") {
    csv = HOUSING_CSV;
  } else if (name === "churn") {
    csv = CHURN_CSV;
  }
  const file = new File([csv], `${name}.csv`, { type: "text/csv" });
  handle(file);
}

// Sample datasets embedded
const TITANIC_CSV = `passenger_id,survived,pclass,name,sex,age,sibsp,parch,ticket,fare,cabin,embarked
1,0,3,"Braund, Mr. Owen Harris",male,22,1,0,A/5 21171,7.25,,S
2,1,1,"Cumings, Mrs. John Bradley",female,38,1,0,PC 17599,71.2833,C85,C
3,1,3,"Heikkinen, Miss. Laina",female,26,0,0,STON/O2. 3101282,7.925,,S
4,1,1,"Futrelle, Mrs. Jacques Heath",female,35,1,0,113803,53.1,C123,S
5,0,3,"Allen, Mr. William Henry",male,35,0,0,373450,8.05,,S
6,0,3,"Moran, Mr. James",male,,0,0,330877,8.4583,,Q
7,0,1,"McCarthy, Mr. Timothy J",male,54,0,0,17463,51.8625,E46,S
8,0,3,"Palsson, Master. Gosta Leonard",male,2,3,1,349909,21.075,,S
9,1,3,"Johnson, Mrs. Oscar W",female,27,0,2,347742,11.1333,,S
10,1,2,"Nasser, Mrs. Nicholas",female,14,1,0,237736,30.0708,,C
11,1,3,"Sandstrom, Miss. Marguerite Rut",female,4,1,1,PP 9549,16.7,G6,S
12,1,1,"Bonnell, Miss. Elizabeth",female,58,0,0,113783,26.55,C103,S
13,0,3,"Saundercock, Mr. William Henry",male,20,0,0,A/5. 2151,8.05,,S
14,0,3,"Andersson, Mr. Anders Johan",male,39,1,5,347082,31.275,,S
15,0,3,"Vestrom, Miss. Hulda Amanda Adolfina",female,14,0,0,350406,7.8542,,S
16,1,2,"Hewlett, Mrs. (Mary D Kingcome)",female,55,0,0,248706,16,,S
17,0,3,"Rice, Master. Eugene",male,2,4,1,382652,29.125,,Q
18,1,2,"Williams, Mr. Charles Eugene",male,,0,0,244373,13,,S
19,0,3,"Vander Planke, Mrs. Julius",female,31,1,0,345763,18,,S
20,1,3,"Masselmani, Mrs. Fatima",female,,0,0,2649,7.225,,C
21,0,2,"Fynney, Mr. Joseph J",male,35,0,0,239865,26,,S
22,1,2,"Beesley, Mr. Lawrence",male,34,0,0,248698,13,D56,S
23,1,3,"McGowan, Miss. Anna",female,15,0,0,330923,8.0292,,Q
24,1,1,"Sloper, Mr. William Thompson",male,28,0,0,113788,35.5,A6,S
25,0,3,"Palsson, Miss. Torborg Danira",female,8,3,1,349909,21.075,,S
26,1,3,"Asplund, Mrs. Carl Oscar",female,38,1,5,347077,31.3875,,S
27,0,3,"Emir, Mr. Farred Chehab",male,,0,0,2631,7.225,,C
28,0,1,"Fortune, Mr. Charles Alexander",male,19,3,2,19950,263.0,C23 C25 C27,S
29,1,3,"O'Dwyer, Miss. Ellen Nellie",female,,0,0,330959,7.8792,,Q
30,0,3,"Todoroff, Mr. Lalio",male,,0,0,349216,7.8958,,S`;

const HOUSING_CSV = `id,price,bedrooms,bathrooms,sqft_living,sqft_lot,floors,waterfront,view,condition,grade,sqft_above,sqft_basement,yr_built,yr_renovated,zipcode,lat,long
1,221900.0,3,1.0,1180,5650,1.0,0,0,3,7,1180,0,1955,0,98178,47.5112,-122.257
2,538000.0,3,2.25,2570,7242,2.0,0,0,3,7,2170,400,1951,1991,98125,47.721,-122.319
3,180000.0,2,1.0,770,10000,1.0,0,0,3,6,770,0,1933,0,98028,47.7379,-122.233
4,604000.0,4,3.0,1960,5000,1.0,0,0,5,7,1050,910,1965,0,98136,47.5208,-122.393
5,510000.0,3,2.0,1680,8080,1.0,0,0,3,8,1680,0,1987,0,98074,47.6168,-122.045
6,1225000.0,4,4.5,5420,101930,1.0,0,0,3,11,3890,1530,2001,0,98053,47.6561,-122.005
7,257500.0,3,2.25,1715,6819,2.0,0,0,3,7,1715,0,1995,0,98003,47.3097,-122.328
8,291850.0,3,1.5,1060,9711,1.0,0,0,3,7,1060,0,1963,0,98198,47.4095,-122.315
9,229500.0,3,1.0,1780,7470,1.0,0,0,3,7,1050,730,1960,0,98146,47.5123,-122.327
10,323000.0,3,2.5,1890,6560,2.0,0,0,3,8,1890,0,2003,0,98038,47.3475,-122.001
11,662500.0,3,2.5,3560,9796,1.0,0,0,4,8,3560,0,1965,0,98007,47.6005,-122.153
12,467000.0,2,1.0,1160,7500,1.0,0,0,4,7,1160,0,1942,0,98052,47.643,-122.102
13,638750.0,3,2.5,1430,7680,2.0,0,0,3,8,1430,0,1990,0,98115,47.702,-122.322
14,599950.0,3,1.0,1370,7035,1.0,0,0,3,7,1370,0,1972,0,98107,47.6664,-122.365
15,799500.0,3,1.75,1810,6300,1.0,0,0,3,8,1810,0,1981,0,98144,47.5757,-122.286
16,285000.0,2,1.0,1290,7900,1.5,0,0,3,7,1290,0,1978,0,98001,47.3394,-122.255
17,304900.0,3,1.0,1750,8400,1.0,0,0,3,7,1290,460,1976,0,98023,47.3097,-122.295
18,339000.0,3,1.0,2100,8000,2.0,0,0,3,7,2100,0,1956,0,98003,47.347,-122.325
19,525000.0,2,1.0,2200,8400,2.0,0,0,3,8,2200,0,1979,0,98042,47.353,-122.061
20,290000.0,3,1.0,2000,8000,2.0,0,0,3,7,2000,0,1959,0,98030,47.3816,-122.171`;

const CHURN_CSV = `customer_id,churn,age,tenure,monthly_charges,total_charges,contract,payment_method,internet_service,gender,senior_citizen,partner,dependents,phone_service,multiple_lines,online_security,online_backup,tech_support,streaming_tv,streaming_movies,paperless_billing
1,0,42,24,65.6,1567.45,Month-to-month,Electronic check,Fiber optic,Female,0,Yes,Yes,Yes,No,No,No,No,Yes,Yes,Yes
2,1,51,12,89.1,1067.40,Month-to-month,Electronic check,Fiber optic,Male,0,No,No,Yes,No,No,No,No,Yes,Yes,Yes
3,0,38,6,79.35,540.85,Month-to-month,Mailed check,Fiber optic,Male,0,No,No,Yes,No,Yes,No,Yes,No,No,Yes
4,0,46,32,85.05,2730.50,Two year,Credit card (automatic),DSL,Female,0,Yes,Yes,Yes,Yes,Yes,Yes,Yes,Yes,Yes,Yes
5,1,52,8,91.75,759.50,Month-to-month,Electronic check,Fiber optic,Female,1,No,Yes,Yes,No,No,No,No,Yes,Yes,Yes
6,0,35,18,78.55,1432.65,One year,Bank transfer (automatic),Fiber optic,Male,0,Yes,No,Yes,Yes,Yes,Yes,No,Yes,Yes,Yes
7,1,43,4,95.85,383.40,Month-to-month,Electronic check,Fiber optic,Male,0,No,No,Yes,No,No,Yes,No,Yes,Yes,Yes
8,0,46,9,83.65,743.85,Month-to-month,Mailed check,Fiber optic,Female,0,Yes,Yes,Yes,Yes,No,Yes,Yes,Yes,Yes,Yes
9,0,43,18,85.45,1538.10,One year,Credit card (automatic),DSL,Male,0,Yes,No,Yes,Yes,Yes,Yes,Yes,Yes,Yes,Yes
10,1,47,12,91.50,1098.00,Month-to-month,Electronic check,Fiber optic,Female,0,No,Yes,Yes,Yes,Yes,No,Yes,Yes,Yes,Yes
11,0,42,24,79.65,1911.60,Two year,Bank transfer (automatic),DSL,Male,0,Yes,Yes,Yes,Yes,Yes,Yes,Yes,Yes,Yes,No
12,0,42,12,80.10,961.20,Month-to-month,Credit card (automatic),Fiber optic,Female,0,Yes,Yes,Yes,Yes,Yes,Yes,Yes,Yes,Yes,Yes
13,0,39,3,75.25,225.75,Month-to-month,Mailed check,Fiber optic,Male,0,No,No,Yes,Yes,Yes,No,Yes,Yes,Yes,Yes
14,0,40,36,74.85,2694.60,Two year,Bank transfer (automatic),DSL,Female,0,Yes,Yes,Yes,Yes,Yes,Yes,Yes,Yes,Yes,No
15,0,40,15,80.05,1200.75,One year,Credit card (automatic),Fiber optic,Male,0,Yes,Yes,Yes,Yes,No,Yes,Yes,Yes,Yes,Yes
16,1,54,8,93.35,746.80,Month-to-month,Electronic check,Fiber optic,Female,1,Yes,No,Yes,Yes,No,Yes,No,Yes,Yes,Yes
17,0,39,22,80.95,1780.90,Two year,Bank transfer (automatic),DSL,Male,0,Yes,Yes,Yes,Yes,Yes,Yes,Yes,Yes,Yes,Yes
18,1,41,10,87.45,874.50,Month-to-month,Electronic check,Fiber optic,Female,0,No,Yes,Yes,Yes,Yes,Yes,No,Yes,Yes,Yes
19,0,38,12,82.30,987.60,One year,Credit card (automatic),Fiber optic,Male,0,Yes,Yes,Yes,Yes,Yes,Yes,Yes,Yes,Yes,Yes
20,1,40,6,87.65,525.90,Month-to-month,Electronic check,Fiber optic,Female,0,Yes,No,Yes,Yes,No,No,Yes,Yes,Yes,Yes
21,0,37,15,80.50,1207.50,One year,Bank transfer (automatic),Fiber optic,Male,0,Yes,Yes,Yes,Yes,Yes,Yes,Yes,Yes,Yes,Yes
22,0,52,30,79.30,2379.00,Two year,Credit card (automatic),DSL,Female,0,Yes,Yes,Yes,Yes,Yes,Yes,Yes,Yes,Yes,Yes
23,0,47,12,88.20,1058.40,One year,Electronic check,Fiber optic,Male,0,Yes,Yes,Yes,Yes,Yes,Yes,Yes,Yes,Yes,Yes
24,1,45,2,86.45,172.90,Month-to-month,Electronic check,Fiber optic,Female,0,No,No,Yes,No,No,No,No,Yes,Yes,Yes
25,0,40,24,83.85,2012.40,Two year,Bank transfer (automatic),DSL,Male,0,Yes,Yes,Yes,Yes,Yes,Yes,Yes,Yes,Yes,Yes
26,0,36,12,75.05,900.60,One year,Credit card (automatic),DSL,Female,0,Yes,Yes,Yes,Yes,Yes,Yes,Yes,Yes,Yes,Yes
27,1,39,4,86.50,346.00,Month-to-month,Electronic check,Fiber optic,Male,0,No,No,Yes,No,Yes,No,No,Yes,Yes,Yes
28,0,40,18,81.65,1469.70,One year,Bank transfer (automatic),Fiber optic,Female,0,Yes,Yes,Yes,Yes,Yes,Yes,Yes,Yes,Yes,Yes
29,0,37,9,77.90,701.10,Month-to-month,Mailed check,DSL,Male,0,Yes,No,Yes,Yes,Yes,Yes,Yes,Yes,Yes,Yes
30,1,46,8,86.30,690.40,Month-to-month,Electronic check,Fiber optic,Female,0,Yes,Yes,Yes,Yes,Yes,Yes,Yes,Yes,Yes,Yes`;
