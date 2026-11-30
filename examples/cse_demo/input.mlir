module {
  func.func @duplicate_product(%x: i32, %y: i32) -> (i32, i32) {
    // Both products are live: dead code elimination alone cannot remove either.
    %first = arith.muli %x, %y : i32
    %second = arith.muli %x, %y : i32
    return %first, %second : i32, i32
  }
}
