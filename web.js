let session = null;
let inputName = null;

document.getElementById("loadModelBtn").onclick = async () => {
  try {
    document.getElementById("error").textContent = "";
    document.getElementById("status").textContent = "Loading model…";

    // ✅ Load your ONNX file with correct name
    session = await ort.InferenceSession.create("./t_MLPNet_model.onnx");

    inputName = session.inputNames[0];

    document.getElementById("status").textContent = "✅ Model Loaded Successfully";
  } catch (err) {
    console.error(err);
    document.getElementById("error").textContent = "Model load error: " + err.message;
    document.getElementById("status").textContent = "❌ Failed to Load Model";
  }
};

// ✅ Predict Function
document.getElementById("predictBtn").onclick = async () => {
  try {
    if (!session) {
      document.getElementById("error").textContent = "⚠️ Please load the model first!";
      return;
    }

    document.getElementById("error").textContent = "";

    // ✅ Read input values
    const pclass = Number(document.getElementById("pclass").value);
    const sex    = Number(document.getElementById("sex").value);
    const age    = Number(document.getElementById("age").value);
    const sibsp  = Number(document.getElementById("sibsp").value);
    const parch  = Number(document.getElementById("parch").value);
    const fare   = Number(document.getElementById("fare").value);

    // ✅ Validation
    if ([pclass, sex, age, sibsp, parch, fare].some(v => isNaN(v))) {
      document.getElementById("error").textContent = "⚠️ Fill all input fields with valid values.";
      return;
    }

    // ✅ Build input tensor
    const data = new Float32Array([pclass, sex, age, sibsp, parch, fare]);
    const inputTensor = new ort.Tensor("float32", data, [1, 6]);

    // ✅ Run model
    const output = await session.run({ [inputName]: inputTensor });

    const outputTensor = output[session.outputNames[0]];
    const logits = Array.from(outputTensor.data);

    // ✅ Display raw logits
    document.getElementById("raw").textContent =
      JSON.stringify(logits, null, 2);

    // ✅ Argmax
    const predicted = logits.indexOf(Math.max(...logits));

    // ✅ Display predicted class
    document.getElementById("prediction").textContent =
      predicted === 1 ? "✅ Survived" : "❌ Did Not Survive";

  } catch (err) {
    console.error(err);
    document.getElementById("error").textContent =
      "Prediction error: " + err.message;
  }
};
