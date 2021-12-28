```
  func @pw_cbsm_conv2d_outer_func_tensor(%input: tensor<?x?x?x?xf32>, %filter: tensor<?x?x?x?xf32>) -> %output: tensor<?x?x?x?xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    
    %KH = tensor.dim %filter, %c0 : tensor<?x?x?x?xf32> // FH
    %KW = tensor.dim %filter, %c1 : tensor<?x?x?x?xf32> // FW
    %KC = tensor.dim %filter, %c2 : tensor<?x?x?x?xf32> // FC
    
    %ON = tensor.dim %output, %c1 : tensor<?x?x?x?xf32> // ON
    %OH = tensor.dim %output, %c1 : tensor<?x?x?x?xf32> // OH
    %OW = tensor.dim %output, %c0 : tensor<?x?x?x?xf32> // OW

    %OF = tensor.dim %output, %c2 : tensor<?x?x?x?xf32> // OF
    
    // out for adds out_adds_kc_tmp <1,OH,OW,1>
    %output = arith.constant dense<0> : tensor<%ONx%OHx%OWx%OFxf32>

    affine.for %on = #map0(%c0) to #map0(%ON) {           // on : 0-on(batch)
        affine.for %of = #map0(%c0) to #map0(%OF) {          // of : 0-of
            // out for adds out_adds_kc_tmp <1,OH,OW,1>
            %out_adds_kc_tmp = arith.constant dense<0> : tensor<%ONx%OHx%OWx%OFxf32>
            affine.for %kc = #map0(%c0) to #map0(%KC) {          // kc : 0-kc (need to add)
                // 1. init kc_out_tmp[OH,OW]
                %output_inner = arith.constant dense<0> : tensor<%OHx%OWxf32>
                // 2. silce input for cbsm
                // input_inner = input[on,:,:,kc]
                // filter_inner = filter[0,0,kc,of]
                %input_inner = tensor.extract_slice %input[%on,0,0,%kc][1,%OH,%OW,1][1,1,1,1] : tensor<?x?x?x?xf32> to tensor<?x?xf32>
                %filter_inner = tensor.extract_slice %filter[0,0,%kc,%of][1,1,1,1][1,1,1,1] : tensor<?x?x?x?xf32> to tensor<?x?xf32>
                // 3. call conv_2d
                call @conv_2d(%input_inner, %filter_inner, %output_inner) : (tensor<?x?xf32>, tensor<?x?xf32>, tensor<?x?xf32>) -> tensor<?x?xf32>
                // 4. accmulate all kc with elementwise add to one of tensor
                %out_adds_kc_tmp =+ %output_inner
            }
            // 5. insert added kc_out to one layer of real output using: output.insert_stride_slice 
            %output = tensor.insert_slice %out_adds_kc_tmp %into %output[%on,0,0,%of][1,%OH,%OW,1][1,1,1,1] : tensor<%OHx%OWxf32> into tensor<%ONx%OHx%OWxOFxf32>
        }
    }
    return %output
  }

  func @conv_2d_tensor(%input:  tensor<?x?xi32>,
               %filter: tensor<?x?xi32>,
               %output: tensor<?x?xi32>) -> tensor<?x?xi32> {
    %0 = linalg.conv_2d
      ins  (%input, %filter: tensor<?x?xi32>, tensor<?x?xi32>)
      outs (%output: tensor<?x?xi32>) -> tensor<?x?xi32>
    return %0 : tensor<?x?xi32>
  }
```